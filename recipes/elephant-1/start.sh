#!/usr/bin/env bash
# Startet Elephant 1 (Qwen3.5-9B Multimodal Decision, BF16 Lossless) (System One Server) lokal auf DGX Spark (sm_121).
# Bietet POST /v1/systemone (Text + Base64-Vision via media/<image:N>), GET /v1/models und GET /health.
#
#   ./start.sh            Modell laden & prüfen, Abbild bauen (einmalig), Server starten & testen
#   ./start.sh neu        erst anhalten, dann neu starten
#   ./stop.sh             anhalten
#   DRY_RUN=1 ./start.sh  nur den docker-Befehl zeigen; lädt, baut und startet nichts
#
# Einstellungen über die Umgebung:
#   PRECISION (bf16 = Standard verlustfrei; fp8 = Opt-in W8A8 via torch._scaled_mm)
#   COMPILE (mlp = Compile-Modus: mlp, none oder auto)
#   PREFIX_CACHE_SLOTS (8 = In-Memory GPU-LRU-Prefix-Cache, 0 = aus)
#   DEBIAS_DEFAULT (1 = zyklische Option-Rotation gemäß SystemOne-Standard, 0 = schneller Einzeldurchlauf)
#   MINDEST_FREI_GIB (20), SPEICHER_GRENZE_GIB (leer = keine cgroup-Grenze), WARTEN_S (300)
#   DATEN_DIR (~/.local/share/nextgen-lab), ABBILD (eigenes repo@sha256:… oder sha256:…)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

# ---- Rezept (fest) ---------------------------------------------------------------------------------------------
KENNUNG=chat-elephant-1
MODELL_REPO=baselabs/elephant-1
MODELL_REVISION=2e80345f1e41b2c1eaff8ae2538c0ac657210c44
MODELL_LISTE=pruefsummen/modell.sha256
MODELL_LISTE_SHA256=09fb6176e6dea0cb5f7618ee3eec1d44d29ce31c737202c0254dcdc83455d8f0
ONEJEV_REPO=https://github.com/OmniJev/OneJev.git
ONEJEV_COMMIT=81ce62f1597c91e46767d4d02d6ac2e18534fe94
REZEPT_DIGEST=sha256:0000000000000000000000000000000000000000000000000000000000000000
BAU_NAME="lab-decision-systemone-cu130:${ONEJEV_COMMIT:0:7}"
PORT=8000

# ---- Einstellungen ---------------------------------------------------------------------------------------------
PRECISION="${PRECISION:-bf16}"
COMPILE="${COMPILE:-mlp}"
PREFIX_CACHE_SLOTS="${PREFIX_CACHE_SLOTS:-8}"
DEBIAS_DEFAULT="${DEBIAS_DEFAULT:-1}"
MINDEST_FREI_GIB="${MINDEST_FREI_GIB:-20}"
SPEICHER_GRENZE_GIB="${SPEICHER_GRENZE_GIB:-}"
WARTEN_S="${WARTEN_S:-300}"
DATEN_DIR="${DATEN_DIR:-$HOME/.local/share/nextgen-lab}"
ABBILD="${ABBILD:-}"
DRY=0; [[ "${DRY_RUN:-0}" == 1 ]] && DRY=1

NAME="lab-$KENNUNG"
NETZ="lab-$KENNUNG"
MODELL_DIR="$DATEN_DIR/modelle/$MODELL_REPO/$MODELL_REVISION"
ARBEIT_DIR="$DATEN_DIR/arbeit/$KENNUNG"

log() { printf '[%s] %s\n' "$KENNUNG" "$*"; }
die() { printf '[%s] FEHLER: %s\n' "$KENNUNG" "$*" >&2; exit 1; }

[[ "$PRECISION" == bf16 || "$PRECISION" == fp8 ]] || die "PRECISION ist bf16 oder fp8"
[[ "$COMPILE" == none || "$COMPILE" == mlp || "$COMPILE" == auto || "$COMPILE" == 0 || "$COMPILE" == 1 ]]   || die "COMPILE ist none, mlp, auto, 0 oder 1"
[[ "$PREFIX_CACHE_SLOTS" =~ ^[0-9]+$ ]] || die "PREFIX_CACHE_SLOTS ist eine ganze Zahl"
[[ "$DEBIAS_DEFAULT" =~ ^[0-9]+$ ]] || die "DEBIAS_DEFAULT ist eine ganze Zahl"
[[ "$MINDEST_FREI_GIB" =~ ^[0-9]+$ ]] || die "MINDEST_FREI_GIB ist eine ganze Zahl"
[[ "$WARTEN_S" =~ ^[1-9][0-9]*$ ]] || die "WARTEN_S ist eine ganze Zahl"
[[ -z "$SPEICHER_GRENZE_GIB" || "$SPEICHER_GRENZE_GIB" =~ ^[1-9][0-9]*$ ]] || die "SPEICHER_GRENZE_GIB ist leer oder eine ganze Zahl"
[[ -z "$ABBILD" || "$ABBILD" =~ ^[a-z0-9][a-z0-9._/:-]*@sha256:[0-9a-f]{64}$ || "$ABBILD" =~ ^sha256:[0-9a-f]{64}$ ]]   || die "ABBILD nur mit Digest"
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
    curl -fL --retry 5 --retry-delay 5 -C - ${auth[@]+"${auth[@]}"} -o "$ziel/$pfad.teil"       "https://huggingface.co/$repo/resolve/$revision/$pfad" || die "$pfad ließ sich nicht laden"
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
  log "baue $BAU_NAME lokal aus $ONEJEV_REPO@${ONEJEV_COMMIT:0:7}"
  DOCKER_BUILDKIT=1 docker build     --build-arg "ONEJEV_REPO=$ONEJEV_REPO"     --build-arg "ONEJEV_REF=$ONEJEV_COMMIT"     -t "$BAU_NAME" -f bau/Dockerfile .
}

probe() {
  local antwort
  antwort=$(curl -sf --max-time 60 "http://$IP:$PORT/v1/systemone"     -H 'Content-Type: application/json'     -d '{"model":"jev-latest","state":{"ticket":"double charge on invoice"},"questions":{"refund":{"type":"noul","instructions":"Is the user requesting a refund?"}}}')     || die "Probe fehlgeschlagen: docker logs -f $NAME"
  [[ "$antwort" == *'"answers"'* ]] || die "Probe gab keine answers zurück"
  log "Probe (/v1/systemone) erfolgreich beantwortet"
}

UMGEBUNG=(
  -e HOME=/work
  -e XDG_CACHE_HOME=/work/.cache
  -e TORCHINDUCTOR_CACHE_DIR=/work/.inductor_cache
  -e MODEL_DIR=/models/m
  -e MODEL_NAME=baselabs/elephant-1
  -e SERVER_HOST=0.0.0.0
  -e "SERVER_PORT=$PORT"
  -e "PRECISION=$PRECISION"
  -e "COMPILE=$COMPILE"
  -e "PREFIX_CACHE_SLOTS=$PREFIX_CACHE_SLOTS"
  -e "DEBIAS_DEFAULT=$DEBIAS_DEFAULT"
  -e HF_HUB_OFFLINE=1
  -e DO_NOT_TRACK=1
)
GRENZE=(); [[ -n "$SPEICHER_GRENZE_GIB" ]] && GRENZE=(--memory "${SPEICHER_GRENZE_GIB}g" --memory-swap "${SPEICHER_GRENZE_GIB}g")

docker_befehl() {
  printf '%s\0' docker run -d --name "$NAME"     --network "$NETZ" --user "$NUTZER" --cap-drop ALL --security-opt no-new-privileges     --read-only --tmpfs /tmp:rw,size=2g --shm-size 1g --pids-limit 4096     ${GRENZE[@]+"${GRENZE[@]}"} --gpus all "${UMGEBUNG[@]}"     -v "$MODELL_DIR:/models/m:ro" -v "$ARBEIT_DIR:/work:rw"     "$1"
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
mkdir -p "$ARBEIT_DIR"/{.cache,.inductor_cache}
mapfile -d '' befehl < <(docker_befehl "$START_ABBILD")
"${befehl[@]}" >/dev/null
IP=$(docker inspect -f "{{(index .NetworkSettings.Networks \"$NETZ\").IPAddress}}" "$NAME")

log "warte auf $NAME ($IP:$PORT)"
beginn=$SECONDS
until curl -sf --max-time 5 "http://$IP:$PORT/health" >/dev/null 2>&1; do
  laeuft || { docker logs --tail 40 "$NAME" >&2 || true; die "Container beendet"; }
  (( SECONDS - beginn < WARTEN_S )) || die "nach $WARTEN_S s nicht bereit"
  sleep 2
done
log "bereit nach $((SECONDS - beginn)) s"
probe
cat <<INFO

  Elephant 1 Multimodal (Qwen3.5-9B, BF16 Lossless) läuft ($PRECISION, compile=$COMPILE, prefix_cache=$PREFIX_CACHE_SLOTS).
    SystemOne  http://$IP:$PORT/v1/systemone
    Modelle    http://$IP:$PORT/v1/models
    Health     http://$IP:$PORT/health
    Netz       $NETZ (intern)
    Anhalten   ./stop.sh

INFO
