"""Form validators.

Every validator also scores the turn (_infer_emotion_slots), so messages typed
inside a form still update the emotion, criticality and escalation slots.
"""
import re
from datetime import datetime, timedelta
from typing import Any, Dict, Text

from rasa_sdk import FormValidationAction, Tracker
from rasa_sdk.executor import CollectingDispatcher
from rasa_sdk.types import DomainDict

from actions.analysis import _infer_emotion_slots
from actions.common import normalize_order_id
from integrations.order_provider import get_order_provider
from integrations.validators import sanitize_address, validate_email

_ORDER_ID = re.compile(r"^ord-\d{5}$", re.IGNORECASE)


def _order_id_slot(
    value: Text,
    dispatcher: CollectingDispatcher,
    tracker: Tracker,
    offer_email_lookup: bool = False,
) -> Dict[Text, Any]:
    """Validate order_id for any form that asks for one.

    Handles a valid ID, reuse of the previous ID, an invalid ID and, with
    offer_email_lookup, "I don't have it" (the return form then looks the
    order up by email).
    """
    out = _infer_emotion_slots(tracker)  # ← emotion + criticality + conv-risk

    # If this slot is not actively requested, just keep the current value
    if tracker.get_slot("requested_slot") != "order_id":
        # Pre-filled (e.g. from the NLU entity): keep it only if valid, otherwise
        # clear it so the form asks for the ID normally.
        out["order_id"] = normalize_order_id(tracker.get_slot("order_id"))
        return out

    if not value:
        previous_id = tracker.get_slot("order_id")
        if previous_id:
            dispatcher.utter_message(text=f"Got it — we’ll use your previous order ID ({previous_id}).")
            out["order_id"] = previous_id
            return out
        dispatcher.utter_message(text="No worries, kindly provide your order ID (e.g., ORD-12345).")
        out["order_id"] = None
        out["lookup_email"] = None
        return out

    text = value.strip().lower()

    if offer_email_lookup and ("don't have" in text or "do not have" in text):
        dispatcher.utter_message(text="No worries — let’s find your order by email instead.")
        out["order_id"] = None
        out["lookup_email"] = None
        return out

    if _ORDER_ID.match(text):
        out["order_id"] = text.upper()
        return out

    dispatcher.utter_message(text="That doesn’t look like a valid order ID (e.g., ORD-12345). Could you recheck it?")
    out["order_id"] = None
    return out


def _latest_intent_name(tracker: Tracker) -> str | None:
    latest = tracker.latest_message or {}
    intent = latest.get("intent") or {}
    return intent.get("name")


def _reuse_ok_common(value: Text, tracker: Tracker, dispatcher: CollectingDispatcher) -> Dict[Text, Any]:
    v = (value or "").strip().lower()
    if v in {"yes", "y"}: return {"reuse_ok": "yes"}
    if v in {"no", "n"}:  return {"reuse_ok": "no"}
    i = _latest_intent_name(tracker)
    if i == "affirm": return {"reuse_ok": "yes"}
    if i == "deny":   return {"reuse_ok": "no"}
    dispatcher.utter_message(text="Please tap Yes or No.")
    return {"reuse_ok": None}


def _reuse_ok_slot(value: Text, dispatcher: CollectingDispatcher, tracker: Tracker) -> Dict[Text, Any]:
    """Validate the yes/no answer to "use the same order?" (typed or a button)."""
    out = _infer_emotion_slots(tracker)
    if tracker.get_slot("requested_slot") != "reuse_ok":
        out["reuse_ok"] = tracker.get_slot("reuse_ok")
        return out
    out.update(_reuse_ok_common(value, tracker, dispatcher))
    return out


class ValidateOrderStatusForm(FormValidationAction):
    def name(self) -> Text:
        return "validate_order_status_form"

    def validate_order_id(
        self, value: Text, dispatcher: CollectingDispatcher, tracker: Tracker, domain: DomainDict
    ) -> Dict[Text, Any]:
        return _order_id_slot(value, dispatcher, tracker)


class ValidateCancelOrderForm(FormValidationAction):
    def name(self) -> Text:
        return "validate_cancel_order_form"

    async def required_slots(self, domain_slots, _dispatcher, tracker, _domain):
        oid = tracker.get_slot("order_id")
        if oid:
            rec = get_order_provider().get_order(oid)
            if rec:
                created = datetime.fromisoformat(rec.get("created_at", "2000-01-01"))
                if rec["status"].lower() == "shipped" or datetime.now() - created > timedelta(hours=24):
                    # Ineligible: skip confirm_cancel so the form completes immediately
                    # and action_cancel_order shows the error without a prior misleading prompt
                    return [s for s in domain_slots if s != "confirm_cancel"]
        return list(domain_slots)

    def validate_order_id(
        self, value: Text, dispatcher: CollectingDispatcher, tracker: Tracker, domain: DomainDict
    ) -> Dict[Text, Any]:
        return _order_id_slot(value, dispatcher, tracker)


class ValidateReturnForm(FormValidationAction):
    def name(self) -> Text:
        return "validate_return_form"

    def validate_order_id(
        self, value: Text, dispatcher: CollectingDispatcher, tracker: Tracker, domain: DomainDict
    ) -> Dict[Text, Any]:
        return _order_id_slot(value, dispatcher, tracker, offer_email_lookup=True)


class ValidateDamageReportForm(FormValidationAction):
    def name(self) -> Text:
        return "validate_damage_report_form"

    def validate_order_id(
        self, value: Text, dispatcher: CollectingDispatcher, tracker: Tracker, domain: DomainDict
    ) -> Dict[Text, Any]:
        return _order_id_slot(value, dispatcher, tracker)

    def validate_issue_description(
        self, value: Text, dispatcher: CollectingDispatcher, tracker: Tracker, domain: DomainDict
    ) -> Dict[Text, Any]:
        out = _infer_emotion_slots(tracker)  # ← always add emotion
        if tracker.get_slot("requested_slot") != "issue_description":
            out["issue_description"] = tracker.get_slot("issue_description")
            return out

        if value and len(value.strip()) >= 5:
            out["issue_description"] = value.strip()
            return out

        dispatcher.utter_message(text="Please add a few more details about the damage.")
        out["issue_description"] = None
        return out


class ValidateAddressUpdateForm(FormValidationAction):
    def name(self) -> Text:
        return "validate_address_update_form"

    async def required_slots(self, domain_slots, _dispatcher, tracker, _domain):
        oid = tracker.get_slot("order_id")
        if oid:
            rec = get_order_provider().get_order(oid)
            if rec and rec["status"].lower() == "shipped":
                # Already shipped: skip new_address, action_update_address will show error
                return [s for s in domain_slots if s != "new_address"]
        return list(domain_slots)

    def validate_order_id(
        self, value: Text, dispatcher: CollectingDispatcher, tracker: Tracker, domain: DomainDict
    ) -> Dict[Text, Any]:
        return _order_id_slot(value, dispatcher, tracker)

    def validate_new_address(
        self, value: Text, dispatcher: CollectingDispatcher, tracker: Tracker, domain: DomainDict
    ) -> Dict[Text, Any]:
        out = _infer_emotion_slots(tracker)  # ← add emotion
        requested = tracker.get_slot("requested_slot")

        if requested != "new_address":
            out["new_address"] = tracker.get_slot("new_address")
            return out

        cleaned = sanitize_address(value)
        if not cleaned or len(cleaned) < 8:
            dispatcher.utter_message(text="Please provide a valid full address including city & ZIP.")
            out["new_address"] = None
            return out

        out["new_address"] = cleaned
        return out


class ValidateOrderLookupByEmailForm(FormValidationAction):
    def name(self) -> Text:
        return "validate_order_lookup_by_email_form"

    def validate_lookup_email(
        self, value: Text, dispatcher: CollectingDispatcher, tracker: Tracker, domain: DomainDict
    ) -> Dict[Text, Any]:
        # Always update emotion + criticality + conv-risk
        out = _infer_emotion_slots(tracker)

        # If not actively asking for this slot → keep old value
        if tracker.get_slot("requested_slot") != "lookup_email":
            out["lookup_email"] = tracker.get_slot("lookup_email")
            return out

        normalized = validate_email(value)
        if normalized:
            out["lookup_email"] = normalized
            return out

        dispatcher.utter_message(response="utter_email_invalid")
        out["lookup_email"] = None
        return out


class ValidatePasswordResetForm(FormValidationAction):
    def name(self) -> Text:
        return "validate_password_reset_form"

    def validate_email(self, value: Text, dispatcher, tracker, domain) -> Dict[Text, Any]:
        out = _infer_emotion_slots(tracker)
        if tracker.get_slot("requested_slot") != "email":
            out["email"] = tracker.get_slot("email")
            return out
        normalized = validate_email(value)
        if normalized:
            out["email"] = normalized
            return out
        dispatcher.utter_message(response="utter_email_invalid")
        out["email"] = None
        return out


class ValidateConfirmReuseAddressForm(FormValidationAction):
    def name(self) -> str:
        return "validate_confirm_reuse_address_form"

    def validate_reuse_ok(
        self, value: Text, dispatcher: CollectingDispatcher, tracker: Tracker, domain: DomainDict
    ) -> Dict[Text, Any]:
        return _reuse_ok_slot(value, dispatcher, tracker)


class ValidateConfirmReuseDamageForm(FormValidationAction):
    def name(self) -> str:
        return "validate_confirm_reuse_damage_form"

    def validate_reuse_ok(
        self, value: Text, dispatcher: CollectingDispatcher, tracker: Tracker, domain: DomainDict
    ) -> Dict[Text, Any]:
        return _reuse_ok_slot(value, dispatcher, tracker)
