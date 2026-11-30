"""Per-turn analysis: emotion, criticality and conversation-level risk.

_infer_emotion_slots runs on every user turn (the form validators call it), so
every message updates the emotion, criticality and escalation slots.
"""
from typing import Any, Dict, List, Optional, Text

from rasa_sdk import Tracker

from actions.aspects import _infer_absa_for_latest_user_turn
from components.criticality import infer_criticality_for_text
from components.emotion import coarse_from_label, ensure_emotion_pipe
from observability.logging_config import get_logger

logger = get_logger(__name__)


_CRIT2SCORE = {"low": 0.3, "medium": 0.5, "high": 0.75}
# Conversation-level thresholds are intentionally higher than per-turn thresholds.
# A single medium turn (turn-level score ~0.70) must NOT push the conversation
# to HIGH — that requires sustained distress across multiple turns.
_SCORE2CRIT = lambda s: ("high" if s>=0.75 else "medium" if s>=0.50 else "low")
_ESCALATION_MAP = {"low":"none","medium":"potential","high":"escalate_now"}


def _coarse(emotion: str) -> str:
    return coarse_from_label(emotion)


def _ensure_pipe():
    return ensure_emotion_pipe()


def _infer_emotion_slots(tracker):
    """Infer emotion + criticality for the latest user message and update conv-risk.

    Used by validators so that every turn inside forms still updates:
      - top_emotion / sentiment / overall_emotion
      - criticality_level / criticality_score / escalation
      - conversation_criticality / conversation_criticality_score / conversation_escalation

    ABSA (aspect-based sentiment) is run for every user turn, but rows are only
    exported if the message contains known aspect terms.
    """
    text = (tracker.latest_message.get("text") or "").strip()
    if not text:
        return {}

    # 1) Emotion
    pipe = _ensure_pipe()
    preds = pipe(text)[0]
    top = max(preds, key=lambda x: x["score"])
    top_label = top["label"]
    sentiment = _coarse(top_label)

    agg = _merge_emotion_aggregate(tracker, top_label)

    # 2) Criticality (use emotion as prior for the model)
    crit = _infer_criticality_slots(text, top_label)
    level = crit["criticality_level"]
    score = float(crit["criticality_score"])
    escalation = crit["escalation"]

    # 3) Conversation-level risk update (uses ONLY criticality)
    conv_state = _update_conversation_risk(
        tracker, level, score,
        reason_code=crit.get("criticality_reason_code", ""),
        explanation=crit.get("criticality_explanation", ""),
    )

    # 4) ABSA: always run; extractor will decide whether to export
    try:
        _infer_absa_for_latest_user_turn(
            tracker=tracker,
            text=text,
            emotion_label=top_label,
            sentiment_label=sentiment,
        )
    except Exception as e:
        logger.exception("ABSA analysis failed: %s", e)

    out = {
        # emotion (business-friendly bucket + smoothing reason)
        "top_emotion": top_label,
        "top_emotion_score": float(top["score"]),
        "sentiment": sentiment,
        "emotion_tally": agg["emotion_tally"],
        "emotion_history": agg["emotion_history"],
        "overall_emotion": agg.get("overall_emotion"),
        "emotion_smoothing_reason": agg.get("emotion_smoothing_reason", ""),
        # per-turn criticality + reason codes
        "criticality_level": level,
        "criticality_score": score,
        "escalation": escalation,
        "criticality_reason_code": crit.get("criticality_reason_code", ""),
        "criticality_explanation": crit.get("criticality_explanation", ""),
        # conversation-level risk (audit fields propagated below)
    }

    # add conversation-level risk slots (includes audit_log + false_trigger)
    out.update(conv_state)
    return out


def _infer_criticality_slots(text: str, emotion: Optional[str]) -> Dict[Text, Any]:
    text = (text or "").strip()
    if not text:
        # safe default
        return {
            "criticality_level": "low",
            "criticality_score": _CRIT2SCORE["low"],
            "escalation": _ESCALATION_MAP["low"],
        }

    result = infer_criticality_for_text(
        text,
        emotion,
        boost_from_emotion=True,   # or False if you decide to ignore emotion prior
        heuristics_enabled=True,   # <-- this enables YAML keyword overrides
    )

    level = (result.get("criticality_level") or "low").lower()
    score = float(result.get("criticality_score") or _CRIT2SCORE.get(level, 0.2))
    escalation = result.get("escalation") or _ESCALATION_MAP.get(level, "none")

    return {
        "criticality_level": level,
        "criticality_score": score,
        "escalation": escalation,
        "criticality_reason_code": result.get("reason_code", ""),    # Task 4
        "criticality_explanation": result.get("explanation", ""),     # Task 4
    }


def _update_conversation_risk(
    tracker: Tracker,
    level: str,
    score: float,
    reason_code: str = "",
    explanation: str = "",
) -> Dict[Text, Any]:
    """
    Update conversation-level risk based on this turn's criticality.

    Week 2 additions:
    ─────────────────
    Task 2 │ FALSE-TRIGGER PENALTY
           │ If the previous N turns were all HIGH but the conversation
           │ subsequently cooled (multiple LOW/MEDIUM turns in a row without
           │ further high signals), we apply a penalty that pushes the
           │ aggregated score DOWN, preventing "stuck escalation" and reducing
           │ alert fatigue.
           │
           │ Rule: if the last _FALSE_TRIGGER_GRACE consecutive turns are all
           │ ≤ medium AND the tally shows prior HIGH turns that never resulted
           │ in an agent action, we subtract _FALSE_TRIGGER_PENALTY from the
           │ aggregated score and record a "false_trigger_candidate" flag.
           │
    Task 3 │ CONFIDENCE DECAY WHEN CONVERSATION COOLS
           │ Base decay factor 0.85 (Week 1). Week 2 makes decay ADAPTIVE:
           │   – If last 3 turns are all LOW  → decay = 0.70 (fast cooling)
           │   – If last 3 turns are all HIGH → decay = 0.95 (slow cooling)
           │   – Otherwise                   → decay = 0.85 (baseline)
           │ This means a single early HIGH does not hold the conversation
           │ score elevated forever; it fades appropriately.
           │
    Task 4 │ ESCALATION AUDIT TRAIL
           │ Every turn appends a structured event to `escalation_audit_log`
           │ (a slot that persists for the session). Each event records:
           │   timestamp, turn, level, score, escalation, reason_code,
           │   explanation, source, matched_keyword, emotion, conv_score.
           │ The audit log is the backbone of the Escalation Audit Trail output.
    """
    from datetime import datetime as _dt

    # ── 0) LOAD HISTORY ─────────────────────────────────────────────────────
    history: List[Dict[str, Any]] = list(tracker.get_slot("criticality_history") or [])
    tally:   Dict[str, int]       = dict(tracker.get_slot("criticality_tally") or {})
    audit_log: List[Dict[str, Any]] = list(tracker.get_slot("escalation_audit_log") or [])

    turn_number = len(history) + 1

    history.append({"level": level, "score": float(score)})
    history = history[-15:]  # keep last 15 turns
    tally[level] = tally.get(level, 0) + 1

    # ── 1) ADAPTIVE DECAY (Task 3) ───────────────────────────────────────────
    recent3 = [h.get("level") for h in history[-3:]]
    if all(l == "low" for l in recent3):
        decay = 0.70   # conversation clearly cooled → fast decay
    elif all(l == "high" for l in recent3):
        decay = 0.95   # sustained distress → slow decay (don't dismiss too fast)
    else:
        decay = 0.85   # baseline

    # Each turn contributes the urgency of its LEVEL (_CRIT2SCORE), not its
    # stored "score": that is the model's confidence in whichever level won,
    # so a confident LOW (0.80) used to count as high urgency and escalate a
    # routine "cancel my order" straight to a human.
    w      = 1.0
    total_w = 0.0
    agg    = 0.0
    for item in reversed(history):
        s = _CRIT2SCORE.get(item.get("level"), _CRIT2SCORE["low"])
        agg    += w * s
        total_w += w
        w      *= decay

    conv_score = agg / max(total_w, 1e-9)

    # ── 2) FALSE-TRIGGER PENALTY (Task 2) ────────────────────────────────────
    # Grace period: how many consecutive non-HIGH turns before we penalise a
    # prior high that was never confirmed by an agent action.
    _FALSE_TRIGGER_GRACE   = 4    # consecutive LOW/MEDIUM turns
    _FALSE_TRIGGER_PENALTY = 0.12  # flat subtraction from conv_score

    false_trigger_candidate = False
    recent_levels = [h.get("level") for h in history[-_FALSE_TRIGGER_GRACE:]]
    prior_high = tally.get("high", 0)
    agent_acted = bool(tracker.get_slot("handoff_requested"))

    if (
        len(recent_levels) == _FALSE_TRIGGER_GRACE
        and all(l in ("low", "medium") for l in recent_levels)
        and prior_high > 0
        and not agent_acted
    ):
        conv_score = max(0.0, conv_score - _FALSE_TRIGGER_PENALTY)
        false_trigger_candidate = True
        logger.info(
            "[conv-risk] FALSE_TRIGGER_PENALTY applied: "
            "prior_high=%d grace_turns=%s new_conv_score=%.2f session=%s",
            prior_high, recent_levels, conv_score, tracker.sender_id,
        )

    # ── 3) MAP SCORE → LEVEL ─────────────────────────────────────────────────
    conv_level     = _SCORE2CRIT(conv_score)
    conv_escalation = _ESCALATION_MAP[conv_level]

    # Guardrail: only lock in escalate_now if there was a genuine per-turn HIGH
    # (not just conv_score drift from accumulated medium turns).
    # false_trigger_candidate cancels this lock.
    prior_turn_highs = [h for h in history if h.get("level") == "high"]
    if prior_turn_highs and not false_trigger_candidate:
        conv_escalation = "escalate_now"
        conv_level      = "high"
        conv_score      = max(conv_score, 0.9)

    # ── 4) ESCALATION AUDIT LOG (Task 4) ─────────────────────────────────────
    # Every turn is logged. Dashboard / ops team can filter on escalation != "none".
    emo   = tracker.get_slot("top_emotion") or "unknown"
    text  = (tracker.latest_message.get("text") or "").strip()

    audit_event: Dict[str, Any] = {
        "ts":              _dt.utcnow().isoformat(timespec="seconds") + "Z",
        "session_id":      tracker.sender_id,
        "turn":            turn_number,
        # Turn-level signal
        "turn_level":      level,
        "turn_score":      round(float(score), 3),
        "turn_escalation": _ESCALATION_MAP.get(level, "none"),
        # Conversation-level aggregated signal
        "conv_level":      conv_level,
        "conv_score":      round(conv_score, 3),
        "conv_escalation": conv_escalation,
        # Explainability (from Week 1)
        "reason_code":     reason_code,
        "explanation":     explanation,
        # Context
        "emotion":         emo,
        "text_preview":    text[:120],
        # Week 2 metadata
        "decay_used":      decay,
        "false_trigger_candidate": false_trigger_candidate,
        "history_snapshot": [h.get("level") for h in history[-5:]],
    }
    audit_log.append(audit_event)
    audit_log = audit_log[-50:]  # keep last 50 events per session

    # Structured log line — one grep-able line per escalation event
    if conv_escalation != "none" or level == "high":
        logger.info(
            "[ESCALATION_AUDIT] session=%s turn=%d "
            "turn_level=%s turn_score=%.2f "
            "conv_level=%s conv_score=%.2f conv_esc=%s "
            "reason=%s decay=%.2f false_trigger=%s emotion=%s text=%r",
            tracker.sender_id,
            turn_number,
            level, float(score),
            conv_level, conv_score, conv_escalation,
            reason_code,
            decay,
            false_trigger_candidate,
            emo,
            text[:80],
        )
    else:
        logger.debug(
            "[conv-risk] session=%s turn=%d level=%s score=%.2f conv=%s/%.2f decay=%.2f",
            tracker.sender_id, turn_number, level, float(score),
            conv_level, conv_score, decay,
        )

    return {
        "criticality_history":     history,
        "criticality_tally":       tally,
        "conversation_criticality": conv_level,
        "conversation_criticality_score": conv_score,
        "conversation_escalation": conv_escalation,
        "escalation_audit_log":    audit_log,            # Task 4
        "false_trigger_candidate": false_trigger_candidate,  # Task 2
    }


def _merge_emotion_aggregate(tracker, new_label):
    """
    Week 1 Task 2: Rolling emotion smoothing per session.

    Applies a recency-weighted window (last 4 turns) so a single ambiguous
    message cannot flip the displayed emotion label. Uses the smooth_emotion()
    function from emotion.py.
    """
    from components.emotion import smooth_emotion

    tally   = tracker.get_slot("emotion_tally") or {}
    history = list(tracker.get_slot("emotion_history") or [])

    tally[new_label] = tally.get(new_label, 0) + 1

    # Apply smoothing BEFORE appending so history = prior turns
    smoothed_label, smooth_reason = smooth_emotion(new_label, history)

    history.append(smoothed_label)   # store smoothed value in history
    if len(history) > 10:
        history.pop(0)

    # overall_emotion = smoothed label for this turn
    overall = smoothed_label

    logger.debug(
        "[emotion-smooth] raw=%s smoothed=%s reason=%s history=%s",
        new_label,
        smoothed_label,
        smooth_reason,
        history[-4:],
    )

    return {
        "emotion_tally": tally,
        "emotion_history": history,
        "overall_emotion": overall,
        "emotion_smoothing_reason": smooth_reason,   # reason code for transparency
    }
