"""Custom actions for the Rasa action server (rasa_sdk --actions actions).

rasa_sdk imports every module in this package and registers each Action
subclass it finds, so a new module needs no registration.

  analysis.py   per-turn emotion, criticality and conversation risk (helpers)
  aspects.py    aspect-based sentiment: CSV export and dashboard insights
  risk.py       emotion / risk / handoff actions
  orders.py     order status, cancel, return, damage report, address change
  account.py    password reset
  forms.py      form validators
  session.py    session start, intent tracking, context, feedback
  reporting.py  dataset CSV row and dashboard push
  common.py     small shared helpers
"""
import os

from components.emotion import ensure_emotion_pipe
from observability.logging_config import configure_logging, get_logger

configure_logging()
logger = get_logger(__name__)

# ── Model preload ────────────────────────────────────────────────────────────
# rasa_sdk imports this package before it opens port 5055, so loading here keeps
# the health check failing until the models are ready. Without it, the first
# user message after a fresh deploy triggers a ~700 MB download and times out.
if os.environ.get("PRELOAD_MODELS", "true").lower() == "true":
    from components.criticality import ensure_crit_pipe
    from components.absa import _ensure_emb_model

    logger.info("model_preload_started")
    ensure_emotion_pipe()
    ensure_crit_pipe()
    _ensure_emb_model()
    logger.info("model_preload_finished")

