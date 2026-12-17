#!/usr/bin/env bash
# Startet OvisOCR3 (Qwen3.5-0.8B Vision-OCR, TensorFold BF16 Lossless + TC-Vision) lokal auf DGX Spark (sm_121).
# Bietet OpenAI-kompatibles /v1/chat/completions (LAI openai-vision), GET /v1/models und GET /health.
#
#   ./start.sh            Modell laden & prüfen, Abbild bauen (einmalig), Server starten & PNG-Probe testen
#   ./start.sh neu        erst anhalten, dann neu starten
#   ./stop.sh             anhalten
#   DRY_RUN=1 ./start.sh  nur den docker-Befehl zeigen; lädt, baut und startet nichts
#
# Einstellungen über die Umgebung:
#   PARALLEL (8 = 6,61 GiB Speicher; bis 8 parallele Streams)
#   KONTEXT (32768), VISION_CACHE_MIB (512), PROMPT_CACHE_GIB (2)
#   MINDEST_FREI_GIB (12), SPEICHER_GRENZE_GIB (leer = keine cgroup-Grenze), WARTEN_S (120)
#   DATEN_DIR (~/.local/share/nextgen-lab), ABBILD (eigenes repo@sha256:… oder sha256:…)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

# ---- Rezept (fest) ---------------------------------------------------------------------------------------------
KENNUNG=chat-ovis-ocr-3
MODELL_REPO=ATH-MaaS/OvisOCR3
MODELL_REVISION=5b252386ba615bd464a5a26597560eaba87dae5c
MODELL_LISTE=pruefsummen/modell.sha256
MODELL_LISTE_SHA256=2ca608f6744087cda154ee5629c7728ee6fd7ae20e59be2312be8d8c4e52aacf
TENSORFOLD_REPO=https://github.com/lailab-laihub/TensorFold.git
TENSORFOLD_COMMIT=294f893695205c007b504a6e2bf55f12f9f51161
REZEPT_DIGEST=sha256:0000000000000000000000000000000000000000000000000000000000000000
BAU_NAME="lab-ovis-ocr-3-tensorfold:${TENSORFOLD_COMMIT:0:7}"
PORT=8000

# ---- Einstellungen ---------------------------------------------------------------------------------------------
PARALLEL="${PARALLEL:-8}"
KONTEXT="${KONTEXT:-32768}"
VISION_CACHE_MIB="${VISION_CACHE_MIB:-512}"
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-2}"
MINDEST_FREI_GIB="${MINDEST_FREI_GIB:-12}"
SPEICHER_GRENZE_GIB="${SPEICHER_GRENZE_GIB:-}"
WARTEN_S="${WARTEN_S:-120}"
DATEN_DIR="${DATEN_DIR:-$HOME/.local/share/nextgen-lab}"
ABBILD="${ABBILD:-}"
DRY=0; [[ "${DRY_RUN:-0}" == 1 ]] && DRY=1

NAME="lab-$KENNUNG"
NETZ="lab-$KENNUNG"
MODELL_DIR="$DATEN_DIR/modelle/$MODELL_REPO/$MODELL_REVISION"
ARBEIT_DIR="$DATEN_DIR/arbeit/$KENNUNG"

log() { printf '[%s] %s\n' "$KENNUNG" "$*"; }
die() { printf '[%s] FEHLER: %s\n' "$KENNUNG" "$*" >&2; exit 1; }

[[ "$PARALLEL" =~ ^[1-9][0-9]*$ ]] || die "PARALLEL ist eine positive ganze Zahl"
[[ "$KONTEXT" =~ ^[1-9][0-9]*$ ]] || die "KONTEXT ist eine positive ganze Zahl"
[[ "$VISION_CACHE_MIB" =~ ^[0-9]+$ ]] || die "VISION_CACHE_MIB ist eine ganze Zahl"
[[ "$PROMPT_CACHE_GIB" =~ ^[0-9]+$ ]] || die "PROMPT_CACHE_GIB ist eine ganze Zahl"
[[ "$MINDEST_FREI_GIB" =~ ^[0-9]+$ ]] || die "MINDEST_FREI_GIB ist eine ganze Zahl"
[[ "$WARTEN_S" =~ ^[1-9][0-9]*$ ]] || die "WARTEN_S ist eine ganze Zahl"
[[ -z "$SPEICHER_GRENZE_GIB" || "$SPEICHER_GRENZE_GIB" =~ ^[1-9][0-9]*$ ]] || die "SPEICHER_GRENZE_GIB ist leer oder eine ganze Zahl"
[[ -z "$ABBILD" || "$ABBILD" =~ ^[a-z0-9][a-z0-9._/:-]*@sha256:[0-9a-f]{64}$ || "$ABBILD" =~ ^sha256:[0-9a-f]{64}$ ]] || die "ABBILD nur mit Digest"
NUTZER="${NUTZER:-$(id -u):$(id -g)}"
[[ "$NUTZER" =~ ^[0-9]+:[0-9]+$ ]] || die "NUTZER ist uid:gid"
[[ "${NUTZER%%:*}" != 0 ]] || die "Der Container läuft nicht als root. Setzen Sie NUTZER=uid:gid != 0"
NEU=0
case "${1:-}" in
  "") ;;
  neu) NEU=1 ;;
  -h|--help|hilfe) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
  *) die "unbekanntes Argument: $1" ;;
esac

laeuft() { [[ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" == true ]]; }

revision_laden() {
  local repo=$1 revision=$2 liste="$PWD/$3" liste_sha=$4 ziel=$5 pfad stempel
  [[ "$(sha256sum "$liste" | cut -d' ' -f1)" == "$liste_sha" ]] || die "$3 wurde verändert"
  mkdir -p "$ziel"
  local -a auth=(); [[ -n "${HF_TOKEN:-}" ]] && auth=(-H "Authorization: Bearer $HF_TOKEN")
  while read -r _ pfad; do
    [[ "$pfad" != /* && "$pfad" != *..* ]] || die "unzulässiger Pfad: $pfad"
    [[ -e "$ziel/$pfad" ]] && continue
    mkdir -p "$ziel/$(dirname "$pfad")"
    log "lade $repo/$pfad"
    curl -fL --retry 5 --retry-delay 5 -C - ${auth[@]+"${auth[@]}"} -o "$ziel/$pfad.teil" \
      "https://huggingface.co/$repo/resolve/$revision/$pfad" || die "$pfad ließ sich nicht laden"
    mv "$ziel/$pfad.teil" "$ziel/$pfad"
  done < "$liste"
  stempel=$(cd "$ziel" && while read -r _ pfad; do stat -c '%n %s %Y' "$pfad"; done < "$liste")
  if [[ "$(cat "$ziel/.geprueft" 2>/dev/null)" == "$stempel" ]]; then
    log "$repo@${revision:0:7}: Prüfsummen schon geprüft"
    return
  fi
  log "$repo@${revision:0:7}: prüfe SHA-256 aller Dateien"
  (cd "$ziel" && sha256sum --quiet -c "$liste") || die "Prüfsumme falsch in $ziel"
  printf '%s' "$stempel" > "$ziel/.geprueft"
}

abbild_bauen() {
  log "baue $BAU_NAME lokal aus $TENSORFOLD_REPO@${TENSORFOLD_COMMIT:0:7}"
  DOCKER_BUILDKIT=1 docker build \
    --build-arg "TENSORFOLD_REPO=$TENSORFOLD_REPO" \
    --build-arg "TENSORFOLD_COMMIT=$TENSORFOLD_COMMIT" \
    -t "$BAU_NAME" -f bau/Dockerfile .
}

probe() {
  local png_b64="iVBORw0KGgoAAAANSUhEUgAAABwAAAAcCAIAAAD9b0jDAAAANElEQVR4nGP8//8/Ay0BEwMNwKgVo1aMWjFqxagVo1aMWjFqxagVo1aMWjFqxVBgBTUAAAwGAf8f0f9jAAAAAElFTkSuQmCC"
  local antwort
  antwort=$(curl -sf --max-time 60 "http://$IP:$PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"texterkennung\",\"temperature\":0,\"max_tokens\":16,\"chat_template_kwargs\":{\"enable_thinking\":false},\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,$png_b64\"}},{\"type\":\"text\",\"text\":\"Describe briefly.\"}]}]}") \
    || die "Probe fehlgeschlagen: docker logs -f $NAME"
  [[ "$antwort" == *'"choices"'* ]] || die "Probe gab keine choices zurück"
  log "Probe (/v1/chat/completions mit Base64-PNG) erfolgreich beantwortet"
}

UMGEBUNG=(
  -e HOME=/work
  -e XDG_CACHE_HOME=/work/.cache
  -e HF_HUB_OFFLINE=1
  -e DO_NOT_TRACK=1
)
GRENZE=(); [[ -n "$SPEICHER_GRENZE_GIB" ]] && GRENZE=(--memory "${SPEICHER_GRENZE_GIB}g" --memory-swap "${SPEICHER_GRENZE_GIB}g")

docker_befehl() {
  printf '%s\0' docker run -d --name "$NAME" \
    --network "$NETZ" --user "$NUTZER" --cap-drop ALL --security-opt no-new-privileges \
    --read-only --tmpfs /tmp:rw,size=512m --pids-limit 4096 \
    ${GRENZE[@]+"${GRENZE[@]}"} --gpus all "${UMGEBUNG[@]}" \
    -v "$MODELL_DIR:/models/m:ro" -v "$ARBEIT_DIR:/work:rw" \
    "$1" \
    serve /models/m \
    --name texterkennung \
    --host 0.0.0.0 \
    --port "$PORT" \
    --vision \
    --no-thinking \
    --context "$KONTEXT" \
    --parallel "$PARALLEL" \
    --vision-image-cache-mib "$VISION_CACHE_MIB" \
    --prompt-cache-gib "$PROMPT_CACHE_GIB"
}

if (( DRY )); then
  log "DRY_RUN: es wird nichts geladen, gebaut oder gestartet"
  mapfile -d '' befehl < <(docker_befehl "${ABBILD:-$BAU_NAME}")
  printf '%q ' "${befehl[@]}"; echo
  exit 0
fi

for b in docker curl sha256sum; do command -v "$b" >/dev/null || die "$b fehlt"; done
docker info >/dev/null 2>&1 || die "Docker antwortet nicht"
mkdir -p "$DATEN_DIR"
exec 8>"$DATEN_DIR/.$KENNUNG.lock"
flock -n 8 || die "ein anderes start.sh läuft schon"
if laeuft; then
  if (( NEU )); then ./stop.sh; else
    log "$NAME läuft schon. Neu starten: ./start.sh neu, anhalten: ./stop.sh"
    exit 0
  fi
fi

revision_laden "$MODELL_REPO" "$MODELL_REVISION" "$MODELL_LISTE" "$MODELL_LISTE_SHA256" "$MODELL_DIR"

if [[ -n "$ABBILD" ]]; then
  docker image inspect "$ABBILD" >/dev/null 2>&1 || docker pull "$ABBILD"
  START_ABBILD="$ABBILD"
else
  docker image inspect "$BAU_NAME" >/dev/null 2>&1 || abbild_bauen
  START_ABBILD=$(docker image inspect -f '{{.Id}}' "$BAU_NAME")
  [[ "$START_ABBILD" == "$REZEPT_DIGEST" ]] || log "Abbild-ID $START_ABBILD"
fi

frei=$(awk '/^MemAvailable:/ { print int($2 / 1048576) }' /proc/meminfo)
(( frei >= MINDEST_FREI_GIB )) || {
  [[ "${SPEICHER_PRUEFEN:-1}" == 0 ]] || die "nur $frei GiB frei, gebraucht rund $MINDEST_FREI_GIB GiB"
  log "Warnung: nur $frei GiB frei"
}
docker network inspect "$NETZ" >/dev/null 2>&1 || docker network create --internal "$NETZ" >/dev/null
docker rm -f "$NAME" >/dev/null 2>&1 || true
mkdir -p "$ARBEIT_DIR"/{.cache,.local}
mapfile -d '' befehl < <(docker_befehl "$START_ABBILD")
"${befehl[@]}" >/dev/null
IP=$(docker inspect -f "{{(index .NetworkSettings.Networks \"$NETZ\").IPAddress}}" "$NAME")

log "warte auf $NAME ($IP:$PORT)"
beginn=$SECONDS
until curl -sf --max-time 5 "http://$IP:$PORT/health" >/dev/null 2>&1; do
  laeuft || { docker logs --tail 40 "$NAME" >&2 || true; die "Container beendet"; }
  (( SECONDS - beginn < WARTEN_S )) || die "nach $WARTEN_S s nicht bereit"
  sleep 1
done
log "bereit nach $((SECONDS - beginn)) s"
probe
cat <<INFO

  OvisOCR3 (Qwen3.5-0.8B Vision-OCR, TensorFold BF16 Lossless + TC-Vision) läuft (parallel=$PARALLEL, vision_cache=${VISION_CACHE_MIB} MiB, prompt_cache=${PROMPT_CACHE_GIB} GiB).
    OpenAI     http://$IP:$PORT/v1/chat/completions
    Modelle    http://$IP:$PORT/v1/models
    Health     http://$IP:$PORT/health
    Netz       $NETZ (intern)
    Anhalten   ./stop.sh

INFO
