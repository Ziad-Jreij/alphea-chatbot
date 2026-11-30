"""Helpers shared by the action modules."""
import os
from pathlib import Path
from typing import Any, Dict, List, Text, Union

from rasa_sdk.events import SlotSet

from integrations.validators import validate_order_id
from observability.logging_config import get_logger

logger = get_logger(__name__)


def clear_context_slots() -> List[Dict[Text, Any]]:
    """Clear slots that shouldn't leak across flows."""
    return [SlotSet("order_id", None), SlotSet("email", None), SlotSet("issue_description", None)]


def normalize_order_id(s: str) -> Text | None:
    return validate_order_id(s)


def _match_folder_owner(path: Union[str, Path]) -> None:
    """Give a dataset file the owner of its folder.

    In Docker the action server runs as root and ./datasets is a bind mount
    owned by the user who cloned the repo, so files it creates would be owned
    by root on the host. This also repairs files written by older versions.
    Does nothing when not running as root.
    """
    if not hasattr(os, "geteuid") or os.geteuid() != 0:
        return
    try:
        folder = os.stat(os.path.dirname(os.path.abspath(path)))
        current = os.stat(path)
        if (current.st_uid, current.st_gid) != (folder.st_uid, folder.st_gid):
            os.chown(path, folder.st_uid, folder.st_gid)
    except OSError as e:
        logger.warning("[dataset] could not set the owner of %s: %s", path, e)
