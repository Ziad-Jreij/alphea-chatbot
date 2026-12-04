#!/usr/bin/env bash
# One-time setup for a fresh clone:
#   1. creates .env from .env.example with every secret and password generated
#      (an existing .env is kept; only empty required values are filled in)
#   2. creates ./models and ./datasets owned by you, not by root
#   3. downloads the pre-trained Rasa model from the latest GitHub release and
#      checks its SHA-256, so you can skip training (--no-model skips this step)
#
# Usage: scripts/setup.sh [--no-model]
set -euo pipefail

cd "$(dirname "$0")/.."

MODEL_URL="${ALPHEA_MODEL_URL:-https://github.com/Ziad-Jreij/alphea-chatbot/releases/latest/download/alphea-model.tar.gz}"
FETCH_MODEL=1
for arg in "$@"; do
  case "$arg" in
    --no-model) FETCH_MODEL=0 ;;
    -h|--help) sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done

bold() { printf '\033[1m%s\033[0m\n' "$*"; }
rand_hex() {  # rand_hex <bytes>
  if command -v openssl >/dev/null 2>&1; then openssl rand -hex "$1"
  else head -c "$1" /dev/urandom | od -An -tx1 | tr -d ' \n'; fi
}
get_env() { grep -E "^$1=" .env | head -n1 | cut -d= -f2- || true; }
set_env() {  # set_env KEY VALUE  (values are hex/URL-safe, no sed escaping needed)
  if grep -qE "^$1=" .env; then sed -i.bak "s|^$1=.*|$1=$2|" .env && rm -f .env.bak
  else printf '%s=%s\n' "$1" "$2" >> .env; fi
}
fill_if_empty() {  # fill_if_empty KEY VALUE
  if [ -z "$(get_env "$1")" ]; then set_env "$1" "$2"; GENERATED+=("$1"); fi
}
sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1; fi
}
# Docker Compose's default project name: the folder name, lowercased, with
# characters other than a-z, 0-9, _ and - removed.
project_name() {
  local name="${COMPOSE_PROJECT_NAME:-$(basename "$PWD")}"
  printf '%s' "$name" | tr '[:upper:]' '[:lower:]' | tr -cd 'a-z0-9_-'
}

command -v docker >/dev/null 2>&1 || { echo "Docker is required: https://docs.docker.com/get-docker/" >&2; exit 1; }
docker compose version >/dev/null 2>&1 || { echo "Docker Compose v2 is required (docker compose ...)." >&2; exit 1; }

GENERATED=()
NEW_ENV=0
if [ ! -f .env ]; then
  cp .env.example .env
  chmod 600 .env
  NEW_ENV=1
fi

# Postgres keeps the password its volume was created with, so a set password is
# never changed. An empty one is generated, unless the volume already exists:
# then it was created by an older docker-compose.yml with the fallback
# password "chatbot", and a new password would lock the stack out.
if [ -z "$(get_env DB_PASSWORD)" ]; then
  if docker volume inspect "$(project_name)_postgres_data" >/dev/null 2>&1; then
    set_env DB_PASSWORD chatbot
    echo "Note: kept DB_PASSWORD=chatbot for the existing Postgres volume. To change it,"
    echo "      run ALTER USER in Postgres first, then update .env."
  else
    set_env DB_PASSWORD "$(rand_hex 16)"
    GENERATED+=(DB_PASSWORD)
  fi
fi
if [ -z "$(get_env DATABASE_URL)" ]; then
  set_env DATABASE_URL "postgresql://$(get_env DB_USER):$(get_env DB_PASSWORD)@localhost:5432/$(get_env DB_NAME)"
fi

fill_if_empty JWT_SECRET_KEY         "$(rand_hex 32)"
fill_if_empty DASHBOARD_INGEST_TOKEN "$(rand_hex 32)"
fill_if_empty RASA_AUTH_TOKEN        "$(rand_hex 32)"
fill_if_empty DASHBOARD_PASSWORD     "$(rand_hex 12)"
fill_if_empty GRAFANA_PASSWORD       "$(rand_hex 12)"

mkdir -p models datasets

if [ "$FETCH_MODEL" = 1 ]; then
  if ls models/*.tar.gz >/dev/null 2>&1; then
    echo "A trained model is already in ./models; skipping download."
  else
    echo "Downloading the pre-trained model..."
    if curl -fL --progress-bar -o models/alphea-model.tar.gz.part "$MODEL_URL"; then
      # A model archive is loaded like code, so check it against the SHA-256
      # published next to it (or ALPHEA_MODEL_SHA256) before using it.
      expected="${ALPHEA_MODEL_SHA256:-$(curl -fsSL "${MODEL_URL}.sha256" 2>/dev/null | cut -d' ' -f1 || true)}"
      actual="$(sha256_of models/alphea-model.tar.gz.part)"
      if [ -z "$expected" ]; then
        echo "Warning: no checksum is published for this model; it was not verified." >&2
      elif [ "$expected" != "$actual" ]; then
        rm -f models/alphea-model.tar.gz.part
        echo "The downloaded model's SHA-256 does not match the published one; it was deleted." >&2
        echo "  expected $expected" >&2
        echo "  got      $actual" >&2
        exit 1
      else
        echo "Checksum OK (SHA-256 $actual)."
      fi
      mv models/alphea-model.tar.gz.part models/alphea-model.tar.gz
    else
      rm -f models/alphea-model.tar.gz.part
      echo
      echo "No pre-trained model could be downloaded. Train one instead (2-20 min depending on CPU):"
      echo "  docker compose run --rm --no-deps --user \"\$(id -u):0\" rasa train"
    fi
  fi
fi

echo
bold "Setup complete."
[ "$NEW_ENV" = 1 ] && echo "Created .env from .env.example."
if [ "${#GENERATED[@]}" -gt 0 ]; then
  echo "Generated: ${GENERATED[*]}"
else
  echo "All required values in .env were already set; nothing generated."
fi
echo
bold "Dashboard login (stored in .env)"
echo "  user:     $(get_env DASHBOARD_USERNAME)"
echo "  password: $(get_env DASHBOARD_PASSWORD)"
if [ "$(get_env CORS_ORIGINS)" = "*" ] || [ "$(get_env RASA_CORS_ORIGINS)" = "*" ]; then
  echo
  echo "CORS_ORIGINS / RASA_CORS_ORIGINS are '*' (fine on localhost). Set them to your"
  echo "domain before exposing the stack; see SECURITY.md."
fi
echo
bold "Next"
if ! ls models/*.tar.gz >/dev/null 2>&1; then
  echo "  docker compose run --rm --no-deps --user \"\$(id -u):0\" rasa train"
fi
echo "  docker compose up -d      # first start downloads ~700 MB of AI models"
echo "  open http://localhost:5001/shop.html      (demo shop with the chat assistant)"
echo "  open http://localhost:5001                (agent dashboard)"
