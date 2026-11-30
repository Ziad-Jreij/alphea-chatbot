"""Account actions."""
from typing import Any, Dict, List, Text

from rasa_sdk import Action, Tracker
from rasa_sdk.events import EventType, SlotSet
from rasa_sdk.executor import CollectingDispatcher

from actions.reporting import with_export


class ActionPasswordReset(Action):
    def name(self) -> Text:
        return "action_password_reset"

    def run(
        self, 
        dispatcher: CollectingDispatcher, 
        tracker: Tracker, 
        domain: Dict[Text, Any]
    ) -> List[Dict[Text, Any]]:
        email = tracker.get_slot("email")

        # Missing email → fallback + export
        if not email:
            dispatcher.utter_message(text="I need the account email to send a reset.")
            events: List[EventType] = [SlotSet("resolution_status", "fallback")]
            return with_export(events, dispatcher, tracker, domain)

        # Reset email sent → resolved + export
        dispatcher.utter_message(text=f"Got it. A password reset email has been sent to {email}.")
        events: List[EventType] = [
            SlotSet("issue_description", None),
            SlotSet("order_id", None),
            SlotSet("resolution_status", "resolved"),
        ]
        return with_export(events, dispatcher, tracker, domain)
