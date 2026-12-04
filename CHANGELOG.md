# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/).

## [1.1.2] — 2026-12-04

### Security
- `DB_PASSWORD` is required: Docker Compose no longer falls back to the password `chatbot`, and the dashboard no longer has a built-in `DATABASE_URL`. `scripts/setup.sh` generates the password; for a Postgres volume created by an older version without one, it keeps `chatbot` so the stack isn't locked out.
- `scripts/setup.sh` checks the downloaded model against the SHA-256 that releases now publish (`alphea-model.tar.gz.sha256`), and deletes it on a mismatch.
- `/metrics` on the dashboard is rate-limited, counts sessions in SQL instead of loading the whole table, and can require a bearer token (`METRICS_TOKEN`).
- The dashboard logs a warning at startup while `CORS_ORIGINS` is `*`, and `setup.sh` points it out.
- Failed logins no longer log the submitted username, which sometimes holds a mistyped password.
- The dashboard's HTML escaping also escapes quotes.
- `.gitignore` covers `.env.*`, everything generated in `datasets/` and SQLite files; `.dockerignore` keeps models, datasets and local caches out of the build context; the CI workflow's token is read-only.
- SECURITY.md: CORS first in the deployment checklist, forward only the chat paths on port 5005, and the new `METRICS_TOKEN`.

### Changed
- README: FAQ and "How Alphea compares" sections. Project metadata in `pyproject.toml` and more keywords in `CITATION.cff`.

## [1.1.1] — 2026-12-01

### Fixed
- Rasa could fail to load its model, and the bot never answered, when its Hugging Face cache had been written by another user (by local training with `docker compose run --user "$(id -u):0" rasa train`, or by an older version) and Rasa needed to add to it ("Permission denied: .../hub/..." in the logs). Seen after upgrading a stack from October 2026. A one-shot `rasa-cache-init` step now gives the cache to Rasa's user before Rasa starts.
- The `rasa` health check reported healthy as soon as the server was up, even with no model loaded. It now requires a loaded model.

## [1.1.0] — 2026-11-30

### Added
- Safety reports have their own intent (`report_safety_issue`: sparks, smoke, fire, burning smells, electric shocks, swollen or leaking batteries, injuries, fumes). The bot first tells the customer to stop using the product and unplug it, then hands the chat to a human, also when a form is in progress. A recognised safety report is always scored High (reason code `SAFETY_REPORT`). Previously these messages fell back to `nlu_fallback`, and the customer got a handoff followed by "Is there anything else I can do?" with no safety advice.

### Changed
- The 90 holdout benchmark labels were reviewed by the maintainer. All kept: on 17 the reviewer leaned towards high, but they stay medium under the rubric. The README explains this, and the published numbers are unchanged (87.8% accuracy, 73.3% high recall).
- `actions/actions.py` (2,000 lines) is split into one module per area: analysis, aspects, risk, orders, account, forms, session, reporting and common. Behaviour is unchanged: a run of every action against 29 conversation states gave identical events, messages, CSV rows and dashboard payloads before and after.
- In the form interruption rules, the handoff is recorded before the risk update, so a High score can no longer cut the rule short.

### Fixed
- Aspect sentiment (ABSA) understands opinion verbs and contractions: "I love the design" is positive (it was neutral), "I don't like the screen" and "the sound isn't good" are negative. Wishes and comparisons are not read as praise ("I'd like to return it", "it looks like new"). New *screen* and *sound* aspects. On a 26-case probe, 23 are now correct (14 before).
- "What can you do?" and "Who made you?" got no reply at all: their chitchat responses were missing from the domain.
- "My parcel is three days late" and similar delay messages are understood as order-status questions (they fell back to "Is there anything else I can do?").

## [1.0.3] — 2026-11-30

### Added
- End-to-end test in CI (`tests/e2e`): builds the whole stack and plays the demo shop's six scenarios over Socket.IO, like the chat widget. It checks each reply, that the criticality the dashboard records matches the scenario's Low / Medium / High tag, that only High hands off to a human, and that the APIs reject unauthenticated requests. The scenarios are read from `webchat/shop.html`, so the page and the test can't drift.

### Changed
- The dashboard shows the six business emotion categories (Frustrated, Anxious, Disappointed, Satisfied, Confused, Neutral) instead of raw model labels. The raw label and its confidence are still shown as "Model output". A positive category on a high-risk message is shown as Neutral, because the model reads some hazard reports as positive ("My charger started sparking and smoking" → excitement, 91%).

### Fixed
- On a fresh database, the two dashboard workers no longer race to create the sessions table. Postgres logged a duplicate-key error on every first start.
- Dataset CSV files written by the action server are owned by the user who owns `datasets/`, not by root. Files written by older versions are repaired on their next write.

## [1.0.2] — 2026-11-22

### Security
- Dashboard dependencies upgraded to fix known vulnerabilities: Flask 3.1.3, Flask-Cors 6.0.5, PyJWT 2.15.1, gunicorn 23.0.0, prometheus-client 0.26.0. Dev tools: pytest 9.0.3, ruff 0.17.5.
- `SECURITY.md` lists the alerts that stay open because their fixes need Python 3.11+ or a major ML-library upgrade, and why their exposure is low.

### Fixed
- Plain return and cancel requests ("I want to return an item") were scored **medium** instead of **low**. A new routine category fixes them. On the dev split, accuracy rose from 83.2% to 86.5%, with high-risk precision and recall unchanged. The holdout numbers are unchanged.
- The `emotion_smoothing_reason` slot set by the action server was missing from the domain, so Rasa logged a warning on every turn and dropped the value.
- Rasa 3.6.21 (patch release) in the Rasa image, and CI and the release workflow train and test with the same version.
- Dependabot knows the project runs on Python 3.10 (`.python-version`), so it stops proposing releases that need 3.11.

## [1.0.1] — 2026-11-22

### Changed
- The three original demo themes (shop, bank, SaaS portal) are replaced by one realistic demo shop, `webchat/shop.html`. It has product cards, a cart, one-click test scenarios for the assistant, the demo order numbers, and a link to the agent dashboard. It works on mobile.
- Fixed a lowercase "i" in a bot reply.

## [1.0.0] — 2026-11-22: first public release

### Added
- `scripts/setup.sh`: one-command setup that generates every secret and password and downloads the pre-trained model.
- Release workflow: pre-built images on GHCR (`ghcr.io/ziad-jreij/alphea-{rasa,actions,dashboard}`) and a trained model attached to each GitHub release.
- Mixed product feedback ("love the design but the battery is awful") has its own rule and response, and runs through ABSA.
- `SECURITY.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `CITATION.cff`, issue and PR templates, Dependabot.

### Changed
- The dashboard calls its API on the page's own origin, so it works on any host, not just `localhost`.
- Webchat themes 1–3 are served by the dashboard and connect to Rasa on the page's host.
- Grafana requires `GRAFANA_PASSWORD`; there is no `admin/admin` fallback.
- `eval_criticality.py` moved to `scripts/`.

### Removed
- The unused `faq` intent, its rule and its response.
- Rasa Enterprise and unused channel boilerplate from `credentials.yml`.
- JWT decoding errors are no longer returned to API clients.

## 2026-10-25: Escalation recall
- Criticality "risk" strategy: seven risk categories (safety, injury, fraud, account takeover, privacy, medical, legal) scored independently in one batched pass. On the holdout set, HIGH recall rose from 10% to 73.3% and accuracy from 37.8% to 87.8%.
- Benchmark split into dev (244) and holdout (90) cases. Repeated-contact detection. Negation and hearsay handling for finance rules.

## 2026-10-25: Tests and CI
- ~155 unit tests, recorded dialogue test stories, GitHub Actions CI (lint, unit, Rasa validate, train, dialogue tests).
- 334-case criticality benchmark and `eval_criticality.py`.
- Dialogue and guardrail fixes found by the new tests.

## 2026-10-24: Security and reproducible builds
- Services refuse to start with missing or default secrets. Internal ports are bound to `127.0.0.1`. Rasa HTTP API token. Rate limiting backed by Redis.
- A fresh clone builds, trains and runs. Dependencies are pinned in `requirements/`.

## 2026-06-20: Production overhaul
- Docker Compose stack, PostgreSQL tracker store and session table, JWT-protected dashboard, Prometheus and Grafana.
- DeBERTa-v3 zero-shot criticality model, optional GPU support.

## 2025-11 to 2025-12: First version
- Rasa e-commerce support bot with emotion detection (GoEmotions), criticality scoring and escalation, aspect-based sentiment analysis, conversation feedback, an agent dashboard, and two automatically generated analytics datasets.
