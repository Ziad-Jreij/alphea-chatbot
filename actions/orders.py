"""Order actions: status lookup, cancellation, returns, damage reports, address changes."""
from datetime import datetime, timedelta
from typing import Any, Dict, List, Text

from rasa_sdk import Action, Tracker
from rasa_sdk.events import EventType, SlotSet
from rasa_sdk.executor import CollectingDispatcher

from actions.analysis import _infer_emotion_slots
from actions.common import clear_context_slots
from actions.reporting import with_export
from integrations.order_provider import get_order_provider


class ActionLookupOrderStatus(Action):
    def name(self) -> Text:
        return "action_lookup_order_status"

    def run(
        self, 
        dispatcher: CollectingDispatcher, 
        tracker: Tracker, 
        domain: Dict[Text, Any]
    ) -> List[Dict[Text, Any]]:
        order_id = tracker.get_slot("order_id")

        # No order id → fallback + export
        if not order_id:
            dispatcher.utter_message(text="I couldn’t find an order ID. Please try again.")
            events: List[EventType] = [SlotSet("resolution_status", "fallback")]
            return with_export(events, dispatcher, tracker, domain)

        rec = get_order_provider().get_order(order_id)

        # Not found → fallback + export
        if not rec:
            dispatcher.utter_message(
                text=f"Sorry, I can’t find {order_id}. Double-check the ID (e.g., ORD-12345)."
            )
            events = [SlotSet("resolution_status", "fallback")]
            return with_export(events, dispatcher, tracker, domain)

        # Found → resolved + export
        dispatcher.utter_message(
            text=f"Order {order_id}: {rec['status']} — ETA {rec['eta']}."
        )
        events = [SlotSet("resolution_status", "resolved")]
        return with_export(events, dispatcher, tracker, domain)


class ActionLookupOrderStatusByEmail(Action):
    def name(self) -> Text:
        return "action_lookup_order_status_by_email"

    def run(self, dispatcher, tracker, domain):
        email = (tracker.get_slot("lookup_email") or "").strip().lower()

        events: List[EventType] = []

        if email:
            _orders  = get_order_provider().find_orders_by_email(email)
            order    = _orders[0] if _orders else None
            order_id = order["order_id"] if order else None

            if order and order_id:
                status = order.get("status", "Unknown")
                eta = order.get("eta", "TBD")

                dispatcher.utter_message(
                    text=f"Found your latest order via {email}: {order_id} — {status}, ETA {eta}."
                )
                events += [
                    SlotSet("lookup_email", None),
                    SlotSet("order_id", order_id),  # optional but useful for continuity
                    SlotSet("resolution_status", "resolved"),
                ]
            else:
                dispatcher.utter_message(text=f"I couldn’t find any orders for {email}.")
                events += [
                    SlotSet("lookup_email", None),
                    SlotSet("resolution_status", "fallback"),
                ]

            # ✅ Always ask for conversation feedback at the end of the email flow
            dispatcher.utter_message(response="utter_ask_conversation_feedback")

            # Export after the final bot message (so the log reflects the full outcome)
            return with_export(events, dispatcher, tracker, domain)

        # If somehow email is empty, keep previous behavior but also request feedback
        dispatcher.utter_message(text="Please share the email you used for your order.")
        dispatcher.utter_message(response="utter_ask_conversation_feedback")

        events += [
            SlotSet("lookup_email", None),
            SlotSet("resolution_status", "fallback"),
        ]
        return with_export(events, dispatcher, tracker, domain)


class ActionCancelOrder(Action):
    def name(self) -> Text:
        return "action_cancel_order"

    def run(self, dispatcher, tracker, domain):
        oid = tracker.get_slot("order_id")
        confirm = tracker.get_slot("confirm_cancel")

        # 1) Missing order ID → fallback + export
        if not oid:
            dispatcher.utter_message(text="I need the order ID to cancel.")
            events: List[EventType] = [SlotSet("resolution_status", "fallback")]
            return with_export(events, dispatcher, tracker, domain)

        rec = get_order_provider().get_order(oid)

        # 2) Order not found → fallback + export
        if not rec:
            dispatcher.utter_message(text=f"Order {oid} not found.")
            events: List[EventType] = clear_context_slots() + [
                SlotSet("resolution_status", "fallback")
            ]
            return with_export(events, dispatcher, tracker, domain)

        created = datetime.fromisoformat(rec.get("created_at", "2025-10-01"))

        # 3) Check eligibility BEFORE asking/checking confirmation — show error immediately
        if rec["status"].lower() == "shipped" or datetime.now() - created > timedelta(hours=24):
            dispatcher.utter_message(
                text=f"Order {oid} can’t be canceled now. You can start a return after delivery."
            )
            events: List[EventType] = clear_context_slots() + [
                SlotSet("resolution_status", "fallback")
            ]
            return with_export(events, dispatcher, tracker, domain)

        # 4) User does NOT confirm → resolved + export
        if not confirm:
            dispatcher.utter_message(text="Okay, I’ll keep the order as is.")
            events: List[EventType] = clear_context_slots() + [
                SlotSet("resolution_status", "resolved")
            ]
            return with_export(events, dispatcher, tracker, domain)

        # 5) Successfully canceled → resolved + export
        dispatcher.utter_message(
            text=f"Order {oid} has been canceled and refunded. You’ll get your refund in 3–5 working days."
        )
        events: List[EventType] = clear_context_slots() + [
            SlotSet("resolution_status", "resolved")
        ]
        return with_export(events, dispatcher, tracker, domain)


class ActionStartReturn(Action):
    def name(self) -> Text:
        return "action_start_return"

    def run(self, dispatcher, tracker, domain) -> List[EventType]:
        events: List[EventType] = []

        # 0) Infer emotion + criticality + conv-risk for this turn
        # (same helper you use in ValidateReturnForm)
        emotion_slots = _infer_emotion_slots(tracker)
        for slot_name, slot_value in emotion_slots.items():
            events.append(SlotSet(slot_name, slot_value))

        oid = tracker.get_slot("order_id")
        reason = tracker.get_slot("return_reason")

        # 1) Missing details → fallback + export
        if not oid or not reason:
            dispatcher.utter_message(text="I’m missing details for the return.")
            events.append(SlotSet("resolution_status", "fallback"))

            return with_export(events, dispatcher, tracker, domain)

        # 2) Order not found → fallback + export
        if not get_order_provider().get_order(oid):
            dispatcher.utter_message(text=f"Order {oid} not found.")
            events.extend(clear_context_slots())
            events.append(SlotSet("resolution_status", "fallback"))

            return with_export(events, dispatcher, tracker, domain)

        # 3) Successful return → resolved + export
        dispatcher.utter_message(
            text=(
                f"Return initiated for {oid} "
                f"(reason: {reason}). You’ll receive a label by email shortly."
            )
        )
        events.extend(clear_context_slots())
        events.append(SlotSet("resolution_status", "resolved"))

        return with_export(events, dispatcher, tracker, domain)


class ActionRecordDamageTicket(Action):
    def name(self) -> Text:
        return "action_record_damage_ticket"

    def run(self, dispatcher, tracker, domain):
        order_id = tracker.get_slot("order_id")
        desc = tracker.get_slot("issue_description")

        # Missing details → fallback + export
        if not order_id or not desc:
            dispatcher.utter_message(
                text="I’m missing some details. Please provide the order ID and a short description."
            )
            events: List[EventType] = [SlotSet("resolution_status", "fallback")]
            return with_export(events, dispatcher, tracker, domain)

        # Ticket created → resolved + export
        dispatcher.utter_message(
            text=f"Ticket created for {order_id}: '{desc}'. A support agent will follow up shortly."
        )
        events: List[EventType] = [
            SlotSet("issue_description", None),
            SlotSet("order_id", None),
            SlotSet("resolution_status", "escalated"),
        ]
        return with_export(events, dispatcher, tracker, domain)


class ActionUpdateAddress(Action):
    def name(self) -> Text: 
        return "action_update_address"

    def run(self, dispatcher, tracker, domain):
        oid = tracker.get_slot("order_id")
        addr = tracker.get_slot("new_address")

        # Missing order ID → fallback + export
        if not oid:
            dispatcher.utter_message(text="I need the order ID to update the address.")
            events: List[EventType] = [SlotSet("resolution_status", "fallback")]
            return with_export(events, dispatcher, tracker, domain)

        rec = get_order_provider().get_order(oid)

        # Order not found → fallback + export
        if not rec:
            dispatcher.utter_message(text=f"Order {oid} not found.")
            events = clear_context_slots() + [SlotSet("resolution_status", "fallback")]
            return with_export(events, dispatcher, tracker, domain)

        # Check eligibility BEFORE asking for / using the address
        if rec["status"].lower() == "shipped":
            dispatcher.utter_message(
                text=f"Order {oid} already shipped; I can’t change the address. Try carrier redirect."
            )
            events = clear_context_slots() + [SlotSet("resolution_status", "fallback")]
            return with_export(events, dispatcher, tracker, domain)

        # addr should always be present here (form only collects it for eligible orders)
        if not addr:
            dispatcher.utter_message(text="I need the new address to proceed.")
            events = clear_context_slots() + [SlotSet("resolution_status", "fallback")]
            return with_export(events, dispatcher, tracker, domain)

        # Successfully updated → resolved + export
        get_order_provider().update_address(oid, addr)
        dispatcher.utter_message(text=f"Address for {oid} updated to: {addr}.")
        events = clear_context_slots() + [SlotSet("resolution_status", "resolved")]
        return with_export(events, dispatcher, tracker, domain)
