"""Conversation outcome: the dataset CSV row and the live dashboard push."""
import csv
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Text

import requests
from rasa_sdk import Action, Tracker
from rasa_sdk.events import EventType, SlotSet
from rasa_sdk.executor import CollectingDispatcher
from rasa_sdk.types import DomainDict

from actions.aspects import _absa_cache, _build_absa_insights
from actions.common import _match_folder_owner
from components.emotion import display_emotion, map_to_business_emotion
from observability.logging_config import get_logger

DASHBOARD_BACKEND_URL = os.environ.get("DASHBOARD_BACKEND_URL", "http://localhost:5001")
DASHBOARD_INGEST_TOKEN = os.environ.get("DASHBOARD_INGEST_TOKEN", "")

logger = get_logger(__name__)


def _final_sentiment_from_conv_crit(conv_level: Optional[str]) -> str:
    level = (conv_level or "medium").lower()
    if level == "low":
        return "positive"
    if level == "high":
        return "negative"
    return "neutral"


class ActionExportConversationSummary(Action):
    def name(self) -> Text:
        return "action_export_conversation_summary"

    def run(
        self,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: DomainDict,
    ) -> List[EventType]:

        session_id = tracker.sender_id
        start_time = tracker.get_slot("session_start_time")
        primary_intent = tracker.get_slot("primary_intent") or "unknown"
        resolution_status = tracker.get_slot("resolution_status") or "unknown"
        conv_level = tracker.get_slot("conversation_criticality")
        conversation_feedback = "not_provided"
        # feedback slot (may be None if user didn't answer yet)
        if tracker.get_slot("conversation_feedback"):
            conversation_feedback = tracker.get_slot("conversation_feedback")
        #conversation_feedback = tracker.get_slot("conversation_feedback") or "not_provided"

        # if final_sentiment not set yet, derive from conversation criticality
        final_sentiment = tracker.get_slot("final_sentiment") or _final_sentiment_from_conv_crit(conv_level)
        handoff = bool(tracker.get_slot("handoff_requested") or False)

        # --- compute total_messages & duration from events ---
        events = list(tracker.events)
        first_ts = None
        last_ts = None
        total_messages = 0

        for e in events:
            etype = e.get("event")
            ts = e.get("timestamp")
            if etype in {"user", "bot"}:
                total_messages += 1
                if ts is not None:
                    if first_ts is None or ts < first_ts:
                        first_ts = ts
                    if last_ts is None or ts > last_ts:
                        last_ts = ts

        if first_ts is not None and last_ts is not None:
            duration_seconds = last_ts - first_ts
        else:
            duration_seconds = 0.0

        # if start_time slot is missing, reconstruct from first_ts
        if not start_time and first_ts is not None:
            start_time = datetime.utcfromtimestamp(first_ts).isoformat()

        row = {
            "Session_ID":              session_id,
            "Start_time":              start_time,
            "User_intent":             primary_intent,
            "Resolution_Status":       resolution_status,
            "Final_Sentiment":         final_sentiment,
            "Top_Emotion":             map_to_business_emotion(tracker.get_slot("top_emotion") or "neutral"),
            "Emotion_Score":           tracker.get_slot("top_emotion_score"),
            "Criticality_Level":       tracker.get_slot("criticality_level") or "low",
            "Criticality_Score":       tracker.get_slot("criticality_score"),
            "Conversation_Escalation": tracker.get_slot("conversation_escalation") or "none",
            "Criticality_Explanation": tracker.get_slot("criticality_explanation") or "",
            "Handoff_to_agent":        "yes" if handoff else "no",
            "total_messages":          total_messages,
            "conversation_duration":   round(duration_seconds),
            "Conversation_Feedback":   conversation_feedback,
        }

        logger.info("[dataset] row=%s", row)

        csv_path = os.path.join("datasets", "conversation_sessions.csv")
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)

        fieldnames = [
            "Session_ID",
            "Start_time",
            "User_intent",
            "Resolution_Status",
            "Final_Sentiment",
            "Top_Emotion",
            "Emotion_Score",
            "Criticality_Level",
            "Criticality_Score",
            "Conversation_Escalation",
            "Criticality_Explanation",
            "Handoff_to_agent",
            "total_messages",
            "conversation_duration",
            "Conversation_Feedback",
        ]

        # --- read existing rows, drop any old row for this session, and rewrite file ---
        existing_rows = []
        if os.path.exists(csv_path):
            with open(csv_path, mode="r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    if r.get("Session_ID") != session_id:
                        existing_rows.append(r)

        # add/replace current row for this session
        existing_rows.append(row)

        with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(existing_rows)
        _match_folder_owner(csv_path)

        # mark that export happened at least once
        return [
            SlotSet("final_sentiment", final_sentiment),
            SlotSet("export_done", True),
        ]


def with_export(
    events: List[EventType],
    dispatcher: CollectingDispatcher,
    tracker: Tracker,
    domain: DomainDict,
) -> List[EventType]:
    """events plus the conversation-summary export (CSV row, final_sentiment).

    Every action that ends a flow returns through this, so each finished
    conversation has an up-to-date row in datasets/conversation_sessions.csv.
    """
    return events + ActionExportConversationSummary().run(dispatcher, tracker, domain)


class ActionPushStateToDashboard(Action):
    def name(self) -> Text:
        return "action_push_state_to_dashboard"

    def run(
        self,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: DomainDict,
    ) -> List[Dict[Text, Any]]:

        import structlog
        sender_id = tracker.sender_id
        structlog.contextvars.bind_contextvars(session_id=sender_id)

        last_user_msg = next(
            (e.get("text") for e in reversed(tracker.events) if e.get("event") == "user"),
            None,
        )
        last_bot_msg = next(
            (e.get("text") for e in reversed(tracker.events) if e.get("event") == "bot"),
            None,
        )

        # ---- Slots (exactly as in your domain.yml) ----
        criticality_level = (tracker.get_slot("criticality_level") or "unknown").lower()
        criticality_score = tracker.get_slot("criticality_score")

        escalation = tracker.get_slot("escalation") or "none"
        conversation_escalation = tracker.get_slot("conversation_escalation") or "none"
        handoff_requested = bool(tracker.get_slot("handoff_requested"))

        # Conversation-level risk
        conversation_criticality = tracker.get_slot("conversation_criticality") or "unknown"
        conversation_criticality_score = tracker.get_slot("conversation_criticality_score")

        # Emotion/sentiment
        top_emotion = tracker.get_slot("top_emotion") or tracker.get_slot("overall_emotion") or "n/a"
        # top_emotion_score is a float slot that may not be initialised in the deployed model;
        # fall back to scanning the event log for the most recent SlotSet with a real value.
        top_emotion_score = tracker.get_slot("top_emotion_score") or next(
            (
                e.get("value")
                for e in reversed(tracker.events)
                if e.get("event") == "slot"
                and e.get("name") == "top_emotion_score"
                and e.get("value") is not None
            ),
            None,
        )
        sentiment = tracker.get_slot("sentiment") or "n/a"

        # Business category for agents (see display_emotion); the raw model
        # label is still sent as "emotion".
        emotion_group = display_emotion(top_emotion, criticality_level)
        if emotion_group != map_to_business_emotion(top_emotion):
            sentiment = "neutral"   # the positive reading was overridden on a high-risk turn

        # ---- Decide dashboard status color (green / black / red) ----
        if handoff_requested or escalation == "escalate_now" or conversation_escalation == "escalate_now":
            status = "red"
        elif criticality_level == "low":
            status = "green"
        else:
            status = "black"

        payload = {
            "session_id": sender_id,

            # For your list view (simple)
            "status": status,
            "criticality": criticality_level,
            "emotion": top_emotion,
            "emotion_score": top_emotion_score,
            "emotion_group": emotion_group,

            # Extra metadata (useful when agent clicks a session)
            "sentiment": sentiment,
            "criticality_score": criticality_score,
            "escalation": escalation,
            "conversation_criticality": conversation_criticality,
            "conversation_criticality_score": conversation_criticality_score,
            "conversation_escalation": conversation_escalation,
            "handoff_requested": handoff_requested,

            "last_user_message": last_user_msg,
            "last_bot_message": last_bot_msg,
            "updated_at": datetime.now(timezone.utc).isoformat(),

            # ── Phase 2: manager-level ABSA insights ──────────────────────────
            "absa_insights": _build_absa_insights(_absa_cache.get(sender_id, [])),
        }

        try:
            resp = requests.post(
                f"{DASHBOARD_BACKEND_URL}/api/update_session",
                json=payload,
                headers={"X-Ingest-Token": DASHBOARD_INGEST_TOKEN},
                timeout=1,
            )
            if not resp.ok:
                logger.error("dashboard_push_rejected", session_id=payload.get("session_id"),
                             status=resp.status_code)
        except Exception as e:
            logger.error("dashboard_push_failed", session_id=payload.get("session_id"), error=str(e))

        return []
