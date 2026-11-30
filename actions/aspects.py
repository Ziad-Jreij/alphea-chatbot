"""Aspect-based sentiment (ABSA): CSV export and dashboard insights."""
import csv
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from rasa_sdk import Tracker

from actions.common import _match_folder_owner
from components.absa import extract_aspect_opinions
from components.emotion import map_to_business_emotion
from observability.logging_config import get_logger

logger = get_logger(__name__)


ABSA_ENABLED_INTENTS = {
    "product_feedback_positive",
    "product_feedback_negative",
    "product_feedback_mixed",
    "report_damaged_product",
    "report_safety_issue",
    "start_return",
    "cancel_order",
    "refund_policy",
    "shipping_times",
}


# ── Phase 2: in-process ABSA accumulator ────────────────────────────────────
# _infer_absa_for_latest_user_turn cannot SlotSet (it has no return path), so
# it writes here; ActionPushStateToDashboard reads and forwards to the backend.
_absa_cache: Dict[str, list] = {}


def _build_absa_insights(rows: list) -> Dict[str, Any]:
    """
    Roll up raw aspect rows into a manager-readable insights dict.

    Output structure (per business aspect):
      {
        "Customer Support": {
          "business_aspect": "customer_support",
          "display":         "Customer Support",
          "mentions":        5,
          "positive":        1,
          "negative":        3,
          "neutral":         1,
          "dominant_sentiment": "negative",
          "top_opinion_terms":  ["rude", "unhelpful", "not helpful"],
          "mean_confidence":    0.84,
          "emotions":           {"frustrated": 2, "disappointed": 1},
        },
        ...
      }

    Also includes a top-level "summary" key with the 3 most-mentioned
    negative business aspects for the dashboard alert strip.
    """
    from collections import defaultdict, Counter

    buckets: Dict[str, Dict] = defaultdict(lambda: {
        "positive": 0, "negative": 0, "neutral": 0,
        "opinion_terms": [], "confidences": [], "emotions": Counter(),
        "business_aspect": "", "display": "",
    })

    for row in rows:
        biz = row.get("business") or "overall_experience"
        display = row.get("business_display") or biz.replace("_", " ").title()
        sent = row.get("sentiment") or "neutral"
        conf = float(row.get("confidence") or 0.5)
        opinion = row.get("opinion_term")
        emotion = row.get("emotion")

        b = buckets[biz]
        b["business_aspect"] = biz
        b["display"] = display
        b[sent] = b.get(sent, 0) + 1
        if opinion:
            b["opinion_terms"].append(opinion)
        b["confidences"].append(conf)
        if emotion:
            b["emotions"][emotion] += 1

    result = {}
    for biz, b in buckets.items():
        pos = b["positive"]
        neg = b["negative"]
        neu = b["neutral"]
        total = pos + neg + neu

        opinions = b["opinion_terms"]
        # Deduplicate, keep top-3 most frequent
        top_opinions = [t for t, _ in Counter(opinions).most_common(3)]

        confs = b["confidences"]
        mean_conf = round(sum(confs) / len(confs), 3) if confs else 0.0

        dominant = "neutral"
        if neg > pos and neg >= neu:
            dominant = "negative"
        elif pos > neg and pos >= neu:
            dominant = "positive"

        top_raw = b["emotions"].most_common(1)[0][0] if b["emotions"] else None
        top_emotion = map_to_business_emotion(top_raw) if top_raw else None

        result[b["display"]] = {
            "business_aspect":    biz,
            "display":            b["display"],
            "mentions":           total,
            "positive":           pos,
            "negative":           neg,
            "neutral":            neu,
            "dominant_sentiment": dominant,
            "top_opinion_terms":  top_opinions,
            "mean_confidence":    mean_conf,
            "top_emotion":        top_emotion,
        }

    # Top-3 negative issues for alert strip (sorted by negative count desc)
    negative_issues = sorted(
        [(k, v) for k, v in result.items() if v["dominant_sentiment"] == "negative"],
        key=lambda x: x[1]["negative"],
        reverse=True,
    )[:3]
    result["__summary__"] = {
        "total_aspects_detected": sum(v["mentions"] for k, v in result.items() if not k.startswith("__")),
        "top_negative_issues":    [k for k, _ in negative_issues],
    }

    return result


def _build_absa_rows_for_message(
    tracker: Tracker,
    text: str,
    aspects: List[Dict[str, Any]],
    emotion_label: Optional[str],
) -> List[Dict[str, Any]]:
    """
    Convert aspect-opinion extraction results + current message into CSV rows.

    Dataset schema (Phase 2 additions marked with *):
      Session_ID, Original_Text, Aspect, Aspect_Term, Opinion_Term,
      Aspect_Sentiment, Confidence, Category,
      Business_Aspect*, Business_Aspect_Display*,   ← manager-level roll-up
      Match_Type*, Similarity*,                     ← explainability fields
      Emotion
    """
    original_text = (text or "").strip()
    if not original_text or not aspects:
        return []

    session_id = tracker.sender_id

    rows: List[Dict[str, Any]] = []
    for a in aspects:
        rows.append(
            {
                "Session_ID":             session_id,
                "Original_Text":          original_text,
                # Fine-grained aspect (unchanged)
                "Aspect":                 a.get("aspect"),
                "Aspect_Term":            a.get("aspect_term"),
                "Opinion_Term":           a.get("opinion_term"),
                "Aspect_Sentiment":       a.get("aspect_sentiment"),
                "Confidence":             a.get("aspect_sentiment_confidence"),
                "Category":               a.get("aspect_category"),
                # Phase 2: business-level roll-up
                "Business_Aspect":        a.get("business_aspect"),
                "Business_Aspect_Display": a.get("business_aspect_display"),
                # Phase 2: explainability
                "Match_Type":             a.get("aspect_match_type", "exact"),
                "Similarity":             a.get("aspect_similarity", 1.0),
                # Emotion context (business bucket + confidence)
                "Emotion":                map_to_business_emotion(emotion_label) if emotion_label else None,
                "Emotion_Score":          tracker.get_slot("top_emotion_score"),
            }
        )

    return rows


def _export_absa_rows(rows: List[Dict[str, Any]]) -> None:
    """
    Append ABSA rows to data/aspect_sentiment_sessions.csv, deduplicating by
    (Session_ID, Original_Text, Aspect, Opinion_Term).
    """
    if not rows:
        logger.info("[ABSA] No rows to export, skipping CSV write")
        return

    base_dir = Path(os.path.dirname(os.path.abspath(__file__))).parent
    csv_path = base_dir / "datasets" / "aspect_sentiment_sessions.csv"

    logger.info("[ABSA] Exporting %d rows to %s", len(rows), csv_path)

    csv_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(rows[0].keys())

    existing_rows: List[Dict[str, Any]] = []
    existing_keys = set()

    if csv_path.exists():
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                existing_rows.append(r)
                key = (
                    r.get("Session_ID"),
                    r.get("Original_Text"),
                    r.get("Aspect"),
                    r.get("Opinion_Term"),
                )
                existing_keys.add(key)

    new_unique_rows: List[Dict[str, Any]] = []
    for r in rows:
        key = (
            r.get("Session_ID"),
            r.get("Original_Text"),
            r.get("Aspect"),
            r.get("Opinion_Term"),
        )
        if key not in existing_keys:
            existing_keys.add(key)
            new_unique_rows.append(r)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in existing_rows:
            writer.writerow(r)
        for r in new_unique_rows:
            writer.writerow(r)
    _match_folder_owner(csv_path)

    logger.info(
        "[ABSA] CSV write complete: %d existing + %d new rows",
        len(existing_rows),
        len(new_unique_rows),
    )


def _infer_absa_for_latest_user_turn(
    tracker: Tracker,
    text: str,
    emotion_label: Optional[str],
    sentiment_label: Optional[str],
) -> None:
    text = (text or "").strip()
    if not text:
        return

    aspects = extract_aspect_opinions(
        text=text,
        sentiment_label=sentiment_label,
        emotion_label=emotion_label,
    )
    if not aspects:
        logger.debug("[ABSA] No aspects found in text=%r, skipping export", text)
        return

    rows = _build_absa_rows_for_message(
        tracker=tracker,
        text=text,
        aspects=aspects,
        emotion_label=emotion_label,
    )
    _export_absa_rows(rows)

    # ── Phase 2: accumulate aspects into session slot for dashboard insights ──
    # We store lightweight dicts (no Original_Text to keep payload small).
    existing: list = list(tracker.get_slot("absa_session_aspects") or [])
    for a in aspects:
        existing.append({
            "aspect":          a.get("aspect"),
            "business":        a.get("business_aspect"),
            "business_display": a.get("business_aspect_display"),
            "sentiment":       a.get("aspect_sentiment"),
            "confidence":      a.get("aspect_sentiment_confidence"),
            "opinion_term":    a.get("opinion_term"),
            "match_type":      a.get("aspect_match_type", "exact"),
            "emotion":         emotion_label,
        })
    # cap at 200 rows per session to stay within slot memory
    if len(existing) > 200:
        existing = existing[-200:]
    # We cannot SlotSet here (no return path) — store on tracker via a module-level
    # cache keyed by sender_id; ActionPushStateToDashboard reads it.
    _absa_cache[tracker.sender_id] = existing
