"""End-to-end tests against a running stack.

Every "Try the assistant" scenario in webchat/shop.html is sent through
Rasa's Socket.IO channel the same way the chat widget sends it (``/greet``,
then the message, in a fresh session). The test then checks that the bot
answered, and that the dashboard recorded the criticality shown on the
scenario's tag (Low / Medium / High), with a human handoff only for High.

The scenarios are read from shop.html, so the page and the test can't drift.

Usage, with the stack running (``docker compose up -d``):

    pip install -r requirements/e2e.txt
    pytest tests/e2e

Settings (environment variables):
    ALPHEA_DASHBOARD_URL        default http://localhost:5001
    ALPHEA_RASA_URL             default http://localhost:5005
    ALPHEA_DASHBOARD_USERNAME   default: DASHBOARD_USERNAME from .env, else admin
    ALPHEA_DASHBOARD_PASSWORD   default: DASHBOARD_PASSWORD from .env
They have their own names because tests/conftest.py sets fake dashboard
credentials for the unit tests.
"""

import os
import re
import threading
import time
import uuid
from pathlib import Path

import pytest
import requests
import socketio

ROOT = Path(__file__).resolve().parents[2]
SHOP = ROOT / "webchat" / "shop.html"
TAG_TO_LEVEL = {"low": "low", "med": "medium", "high": "high"}
EMOTION_GROUPS = {"frustrated", "anxious", "disappointed", "satisfied", "confused", "neutral"}

REPLY_TIMEOUT = 120   # first message of a run loads the models
QUIET_SECONDS = 4     # a turn is over after this long without a new bot message
DASHBOARD_TIMEOUT = 30


def _dotenv() -> dict:
    path = ROOT / ".env"
    values = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip("'\"")
    return values


_DOTENV = _dotenv()


def setting(name: str, dotenv_name: str = "", default: str = "") -> str:
    return os.environ.get(name) or (_DOTENV.get(dotenv_name) if dotenv_name else "") or default


DASHBOARD_URL = setting("ALPHEA_DASHBOARD_URL", default="http://localhost:5001").rstrip("/")
RASA_URL = setting("ALPHEA_RASA_URL", default="http://localhost:5005").rstrip("/")


def shop_scenarios(html: str) -> list:
    """(message, tag) pairs from the SCENARIOS array in shop.html."""
    block = re.search(r"const SCENARIOS = \[(.*?)\];", html, re.S)
    assert block, "SCENARIOS array not found in shop.html"
    return re.findall(r'say:\s*"((?:[^"\\]|\\.)*)".*?level:\s*"(\w+)"', block.group(1))


SCENARIOS = shop_scenarios(SHOP.read_text(encoding="utf-8"))


def chat(messages: list) -> tuple:
    """Send messages in one new session; return (session_id, [(turn, text), ...])."""
    session_id = f"e2e-{uuid.uuid4().hex[:12]}"
    replies = []
    lock = threading.Lock()
    turn = {"index": -1}
    confirmed = threading.Event()

    client = socketio.Client(reconnection=False)

    @client.on("session_confirm")
    def _on_confirm(*_):
        confirmed.set()

    @client.on("bot_uttered")
    def _on_bot(data):
        with lock:
            replies.append((turn["index"], (data or {}).get("text") or "", time.monotonic()))

    client.connect(RASA_URL, transports=["polling"], socketio_path="socket.io", wait_timeout=30)
    try:
        client.emit("session_request", {"session_id": session_id})
        assert confirmed.wait(15), "Rasa did not confirm the Socket.IO session"
        for index, message in enumerate(messages):
            with lock:
                turn["index"] = index
                before = len(replies)
            client.emit("user_uttered", {"message": message, "session_id": session_id})
            deadline = time.monotonic() + REPLY_TIMEOUT
            while True:
                time.sleep(0.25)
                with lock:
                    answered = len(replies) > before
                    last_at = replies[-1][2] if replies else 0.0
                if answered and time.monotonic() - last_at > QUIET_SECONDS:
                    break
                assert time.monotonic() < deadline, f"no reply to {message!r} within {REPLY_TIMEOUT}s"
    finally:
        client.disconnect()
    return session_id, [(t, text) for t, text, _ in replies]


@pytest.fixture(scope="module")
def token() -> str:
    password = setting("ALPHEA_DASHBOARD_PASSWORD", "DASHBOARD_PASSWORD")
    if not password:
        pytest.fail("Set ALPHEA_DASHBOARD_PASSWORD or DASHBOARD_PASSWORD in .env")
    r = requests.post(f"{DASHBOARD_URL}/api/auth/login",
                      json={"username": setting("ALPHEA_DASHBOARD_USERNAME", "DASHBOARD_USERNAME", "admin"),
                            "password": password},
                      timeout=10)
    assert r.status_code == 200, f"dashboard login failed: {r.status_code} {r.text[:200]}"
    return r.json()["access_token"]


def dashboard_session(session_id: str, token: str, last_message: str) -> dict:
    """Poll the dashboard until it has recorded last_message for this session."""
    deadline = time.monotonic() + DASHBOARD_TIMEOUT
    data = {}
    while time.monotonic() < deadline:
        r = requests.get(f"{DASHBOARD_URL}/api/sessions/{session_id}",
                         headers={"Authorization": f"Bearer {token}"}, timeout=10)
        if r.status_code == 200:
            data = r.json()
            if data.get("last_user_message") == last_message:
                return data
        time.sleep(1)
    pytest.fail(f"dashboard never recorded {last_message!r} for {session_id} (last seen: {data})")


def test_shop_lists_six_scenarios():
    assert len(SCENARIOS) == 6
    assert {tag for _, tag in SCENARIOS} <= set(TAG_TO_LEVEL)


@pytest.mark.parametrize("path", ["/shop.html", "/webchat.html", "/"])
def test_pages_are_served(path):
    r = requests.get(f"{DASHBOARD_URL}{path}", timeout=10)
    assert r.status_code == 200
    assert "<html" in r.text.lower()


def test_served_shop_matches_repository():
    served = requests.get(f"{DASHBOARD_URL}/shop.html", timeout=10).text
    assert shop_scenarios(served) == SCENARIOS


def test_apis_require_auth():
    assert requests.get(f"{DASHBOARD_URL}/api/sessions", timeout=10).status_code == 401
    bad = {"Authorization": "Bearer not.a.token"}
    assert requests.get(f"{DASHBOARD_URL}/api/sessions", headers=bad, timeout=10).status_code == 401
    assert requests.get(f"{RASA_URL}/conversations/e2e/tracker", timeout=10).status_code == 401


@pytest.mark.parametrize("message,tag", SCENARIOS, ids=[m for m, _ in SCENARIOS])
def test_shop_scenario(message, tag, token):
    session_id, replies = chat(["/greet", message])
    answer = [text for turn, text in replies if turn == 1 and text]
    assert answer, f"no text reply to {message!r}"

    record = dashboard_session(session_id, token, message)
    expected = TAG_TO_LEVEL[tag]
    assert record.get("criticality") == expected, (
        f"{message!r}: the shop tag says {expected}, the bot scored {record.get('criticality')} "
        f"(reply: {answer[0][:120]!r})"
    )
    assert bool(record.get("handoff_requested")) == (expected == "high"), (
        f"{message!r}: handoff_requested={record.get('handoff_requested')} for a {expected} message"
    )
    group = record.get("emotion_group")
    assert group in EMOTION_GROUPS, f"{message!r}: emotion_group={group!r} is not a business category"
    if expected == "high":
        assert group != "satisfied", f"{message!r}: a high-risk message is shown as Satisfied"
