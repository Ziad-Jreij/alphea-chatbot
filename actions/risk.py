"""Emotion, criticality and human-handoff actions."""
from typing import Any, Dict, List, Text

from rasa_sdk import Action, Tracker
from rasa_sdk.events import EventType, FollowupAction, SlotSet
from rasa_sdk.executor import CollectingDispatcher

from actions.analysis import (
    _CRIT2SCORE,
    _ESCALATION_MAP,
    _coarse,
    _ensure_pipe,
    _infer_criticality_slots,
    _merge_emotion_aggregate,
    _update_conversation_risk,
)
from actions.reporting import with_export
from observability.logging_config import get_logger

logger = get_logger(__name__)

SAFETY_INTENT = "report_safety_issue"


def _latest_intent(tracker: Tracker) -> str | None:
    return ((tracker.latest_message or {}).get("intent") or {}).get("name")


class ActionInferEmotion(Action):
    def name(self) -> Text:
        return "action_infer_emotion"

    def run(
        self,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: Dict[Text, Any],
    ) -> List[EventType]:
        text = (tracker.latest_message.get("text") or "").strip()
        if not text:
            return []

        pipe = _ensure_pipe()
        preds = pipe(text)[0]
        top = max(preds, key=lambda x: x["score"])
        top_label = top["label"]
        sentiment = _coarse(top_label)

        top3 = sorted(
            ((p["label"], float(p["score"])) for p in preds),
            key=lambda x: x[1],
            reverse=True,
        )[:3]

        agg = _merge_emotion_aggregate(tracker, top_label)
        overall = agg.get("overall_emotion")

        logger.info(
            "[emotion] text=%r -> top_emotion=%s sentiment=%s top3=%s overall=%s",
            text,
            top_label,
            sentiment,
            top3,
            overall,
        )

        events: List[EventType] = [
            SlotSet("top_emotion", top_label),
            SlotSet("top_emotion_score", float(top["score"])),
            SlotSet("sentiment", sentiment),
            SlotSet("emotion_tally", agg["emotion_tally"]),
            SlotSet("emotion_history", agg["emotion_history"]),
            SlotSet("overall_emotion", overall),
        ]

        return events


class ActionUpdateConversationRisk(Action):
    def name(self) -> str: 
        return "action_update_conversation_risk"

    def run(
        self,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        # TURN-LEVEL CRITICALITY
        text = (tracker.latest_message.get("text") or "").strip()
        emo_for_prior = tracker.get_slot("top_emotion")

        crit = _infer_criticality_slots(text, emo_for_prior)
        level = (crit.get("criticality_level") or "low").lower()
        score = float(crit.get("criticality_score") or _CRIT2SCORE.get(level, 0.2))
        turn_escalation = crit.get("escalation") or _ESCALATION_MAP.get(level, "none")

        # A recognised safety report is high risk whatever the model scored,
        # so the dashboard never shows a hazard handed off as "medium".
        if _latest_intent(tracker) == SAFETY_INTENT and level != "high":
            level, turn_escalation = "high", _ESCALATION_MAP["high"]
            score = max(score, _CRIT2SCORE["high"])
            crit["criticality_reason_code"] = "SAFETY_REPORT"
            crit["criticality_explanation"] = "The customer reported a safety hazard."

        # CONVERSATION-LEVEL RISK (shared helper)
        conv_state = _update_conversation_risk(
            tracker, level, score,
            reason_code=crit.get("criticality_reason_code", ""),
            explanation=crit.get("criticality_explanation", ""),
        )

        events: List[EventType] = [
            SlotSet("criticality_level", level),
            SlotSet("criticality_score", score),
            SlotSet("escalation", turn_escalation),
            SlotSet("criticality_reason_code", crit.get("criticality_reason_code", "")),
            SlotSet("criticality_explanation", crit.get("criticality_explanation", "")),
        ]

        for k, v in conv_state.items():
            events.append(SlotSet(k, v))

        # ---- NEW: trigger escalation immediately if needed ----
        conv_escalation = conv_state.get("conversation_escalation") or "none"
        already_handed_off = bool(tracker.get_slot("handoff_requested"))

        if conv_escalation == "escalate_now" and not already_handed_off:
            # Schedule the escalation action, which will utter_handoff_ack
            events.append(FollowupAction("action_escalate_now"))

        return events


class ActionEscalateNow(Action):
    def name(self) -> Text:
        return "action_escalate_now"

    def run(self, dispatcher, tracker, domain):
        dispatcher.utter_message(response="utter_handoff_ack")

        events: List[EventType] = [
            SlotSet("resolution_status", "escalated"),
            SlotSet("handoff_requested", True),
            FollowupAction("action_push_state_to_dashboard"),  # <-- add this
        ]

        return with_export(events, dispatcher, tracker, domain)


class ActionOfferHandoff(Action):
    def name(self) -> Text:
        return "action_offer_handoff"

    def run(
        self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: Dict[Text, Any]
    ) -> List[Dict[Text, Any]]:
        # Gentle handoff prompt
        dispatcher.utter_message(
            text="This looks a bit urgent. Would you like me to bring a human agent into the chat?"
        )
        return [SlotSet("resolution_status", "escalated")]


class ActionRequestHandoff(Action):
    def name(self) -> Text: 
        return "action_request_handoff"

    def run(self, dispatcher, tracker, domain) -> List[EventType]:
        overall = tracker.get_slot("overall_emotion") or "unknown"
        last = tracker.get_slot("top_emotion") or "unknown"

        # internal log for ops/agent UI pickup
        logger.info(
            f"[handoff] ticket created | overall={overall} last={last} | conv_id={tracker.sender_id}"
        )

        # Safety advice comes before utter_handoff_ack (sent by the rule),
        # on every handoff path: the safety rule and the form interruptions.
        if _latest_intent(tracker) == SAFETY_INTENT:
            dispatcher.utter_message(response="utter_safety_first")

        return [
            SlotSet("resolution_status", "escalated"),
            SlotSet("handoff_requested", True),
        ]
