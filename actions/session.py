"""Conversation flow: session start, intent tracking, context, feedback."""
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Text

from rasa_sdk import Action, Tracker
from rasa_sdk.events import ActionExecuted, EventType, SessionStarted, SlotSet
from rasa_sdk.executor import CollectingDispatcher
from rasa_sdk.types import DomainDict

from actions.aspects import ABSA_ENABLED_INTENTS, _infer_absa_for_latest_user_turn
from actions.common import clear_context_slots, normalize_order_id
from actions.reporting import with_export
from observability.logging_config import get_logger

logger = get_logger(__name__)


class ActionSessionStart(Action):
    def name(self) -> Text:
        return "action_session_start"

    def run(
        self,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: DomainDict,
    ) -> List[EventType]:
        """Initialise analytics and conv-risk slots for each new session."""

        now = datetime.now(timezone.utc).isoformat()

        events: List[EventType] = [
            SessionStarted(),
            SlotSet("session_start_time", now),

            # reset export guard
            SlotSet("export_done", False),

            # reset high-level outcome slots
            SlotSet("primary_intent", None),
            SlotSet("resolution_status", None),
            SlotSet("final_sentiment", None),
            SlotSet("handoff_requested", False),

            # reset conversation-level risk
            SlotSet("conversation_criticality", "low"),
            SlotSet("conversation_criticality_score", 0.0),
            SlotSet("conversation_escalation", "none"),
            SlotSet("criticality_history", []),
            SlotSet("criticality_tally", {}),

            # reset emotion aggregates
            SlotSet("emotion_tally", {}),
            SlotSet("emotion_history", []),
            SlotSet("overall_emotion", None),
            SlotSet("top_emotion", None),
            SlotSet("sentiment", None),
        ]

        # let Rasa listen for the first user message of the new session
        events.append(ActionExecuted("action_listen"))
        return events


class ActionSetPrimaryIntent(Action):
    def name(self) -> Text:
        return "action_set_primary_intent"

    def run(
        self,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: DomainDict,
    ) -> List[EventType]:
        intent_name = tracker.latest_message.get("intent", {}).get("name")
        events: List[EventType] = [
            SlotSet("primary_intent", intent_name),
        ]

        # --- NEW: ABSA hook for all feedback intents ---
        if intent_name in ABSA_ENABLED_INTENTS:
            text = (tracker.latest_message.get("text") or "").strip()
            emo = tracker.get_slot("top_emotion")
            sentiment = tracker.get_slot("sentiment")  # your coarse sentiment slot

            _infer_absa_for_latest_user_turn(
                tracker=tracker,
                text=text,
                emotion_label=emo,
                sentiment_label=sentiment,
            )

        return events


class ActionClearContext(Action):
    def name(self) -> Text:
        return "action_clear_context"

    def run(self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:
        events = clear_context_slots() + [SlotSet("emotion_tally", None), SlotSet("overall_emotion", None)]
        # This runs at the start of a new flow, in the same turn as the user's
        # message. Keep an order ID given in that message ("cancel ORD-12345")
        # so the form doesn't ask for it again; only stale context is cleared.
        current_oid = normalize_order_id(next(tracker.get_latest_entity_values("order_id"), None))
        if current_oid:
            events.append(SlotSet("order_id", current_oid))
        return events


class ActionSoftAffirmation(Action):
    def name(self) -> str:
        return "action_soft_affirmation"

    def run(self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: dict):
        # prevent back-to-back soft prompts within 20 seconds
        last = tracker.get_slot("last_soft_affirmation_ts")
        now = datetime.now(timezone.utc)
        if last:
            try:
                last_dt = datetime.fromisoformat(last)
                if last_dt.tzinfo is None:
                    last_dt = last_dt.replace(tzinfo=timezone.utc)
                if (now - last_dt) < timedelta(seconds=20):
                    # silently skip repeating the same menu
                    return []
            except (ValueError, TypeError) as exc:
                logger.warning("[soft_affirmation] Could not parse timestamp %r: %s", last, exc)

        dispatcher.utter_message(
            text="Got it—just to be sure, what would you like to do?",
            buttons=[
                {"title": "Track my order", "payload": "/ask_order_status"},
                {"title": "Report damaged item", "payload": "/report_damaged_product"},
                {"title": "Reset password", "payload": "/reset_password"},
                {"title": "Talk to a human", "payload": "/talk_to_human"},
            ],
        )
        return [SlotSet("last_soft_affirmation_ts", now.isoformat())]


class ActionAfterReuseConfirm(Action):
    def name(self) -> Text:
        return "action_after_reuse_confirm"

    def run(self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: DomainDict):
        reuse = tracker.get_slot("reuse_ok")
        events = [SlotSet("reuse_ok", None)]  # clear temp slot
        if reuse == "no":
            events.append(SlotSet("order_id", None))  # force asking new order id
            dispatcher.utter_message(text="No problem—let’s use a different order.")
        else:
            dispatcher.utter_message(text="Great, I’ll use the same order.")
        return events


class ActionMarkFallback(Action):
    def name(self) -> Text:
        return "action_mark_fallback"

    def run(self, dispatcher, tracker, domain):
        current = tracker.get_slot("resolution_status")
        if not current or current == "unknown":
            return [SlotSet("resolution_status", "fallback")]
        return []


class ActionStoreFeedbackAndExport(Action):
    def name(self) -> Text:
        return "action_store_feedback_and_export"

    def run(
        self,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: DomainDict,
    ) -> List[EventType]:

        feedback = tracker.get_slot("conversation_feedback")

        logger.info(
            "[feedback] session_id=%s feedback_slot=%r intent=%s",
            tracker.sender_id,
            feedback,
            tracker.latest_message.get("intent", {}).get("name"),
        )

        if feedback and feedback != "not_provided":
            dispatcher.utter_message(text="Thanks for your feedback! ")
        else:
            dispatcher.utter_message(text="Thanks for chatting with us! ")

        # Replaces this session's earlier row, now with the feedback
        return with_export([], dispatcher, tracker, domain)
