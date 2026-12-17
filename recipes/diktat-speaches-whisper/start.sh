#!/usr/bin/env bash
# Startet Diktat mit Speaches (faster-whisper) und Whisper large-v3 ohne LAI.
#
#   ./start.sh            Modell laden und prüfen, Abbild per Digest holen, Engine starten, eine Probeanfrage
#   ./start.sh neu        erst anhalten, dann neu starten
#   ./stop.sh             anhalten
#   DRY_RUN=1 ./start.sh  nur den docker-Befehl zeigen; lädt und startet nichts
#
# Einstellungen über die Umgebung:
#   RECHENART (default; float16, int8_float16 …, faster-whisper compute_type), MINDEST_FREI_GIB (8),
#   SPEICHER_GRENZE_GIB (leer = keine cgroup-Grenze), DATEN_DIR (~/.local/share/nextgen-lab), WARTEN_S (600),
#   HF_TOKEN (nur falls Hugging Face es verlangt; wird nie ausgegeben)
#
# Schutzrahmen: internes Docker-Netz ohne Weg nach außen, kein root im Container, --cap-drop ALL,
# no-new-privileges, Dateisystem schreibgeschützt bis auf /work und /tmp, Modell nur lesbar.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

# ---- Rezept (fest) ---------------------------------------------------------------------------------------------
KENNUNG=diktat-speaches-whisper
MODELL_REPO=Systran/faster-whisper-large-v3
MODELL_REVISION=edaa852ec7e145841d8ffdb056a99866b5f0a478
MODELL_LISTE=pruefsummen/modell.sha256
MODELL_LISTE_SHA256=e76077ff9a927fc322269bcbc29a0ba37b93d97f01dfba78cd1258db270560cc
# Speaches 0.9.0-rc.3, Tag 0.9.0-rc.3-cuda, Manifest für linux/arm64 (CUDA 12.9.0)
ABBILD=ghcr.io/speaches-ai/speaches@sha256:66cf848d7dabec48d55390a2137494e708d7c940704821425279feff50f959ee
PORT=8000

# ---- Einstellungen ---------------------------------------------------------------------------------------------
RECHENART="${RECHENART:-default}"
MINDEST_FREI_GIB="${MINDEST_FREI_GIB:-8}"
SPEICHER_GRENZE_GIB="${SPEICHER_GRENZE_GIB:-}"
WARTEN_S="${WARTEN_S:-600}"
DATEN_DIR="${DATEN_DIR:-$HOME/.local/share/nextgen-lab}"
DRY=0; [[ "${DRY_RUN:-0}" == 1 ]] && DRY=1

NAME="lab-$KENNUNG"
NETZ="lab-$KENNUNG"
# Speaches findet Modelle nur im Cache-Aufbau von Hugging Face: models--<org>--<name>/snapshots/<revision>/.
# Das Skript legt die geprüften Dateien genau dort ab und hängt den ganzen Cache nur lesbar ein.
CACHE_DIR="$DATEN_DIR/hf-cache/$KENNUNG"
REPO_DIR="$CACHE_DIR/models--${MODELL_REPO//\//--}"
MODELL_DIR="$REPO_DIR/snapshots/$MODELL_REVISION"
ARBEIT_DIR="$DATEN_DIR/arbeit/$KENNUNG"

log() { printf '[%s] %s\n' "$KENNUNG" "$*"; }
die() { printf '[%s] FEHLER: %s\n' "$KENNUNG" "$*" >&2; exit 1; }

# ---- Eingaben prüfen -------------------------------------------------------------------------------------------
[[ "$RECHENART" =~ ^(default|auto|int8|int8_float16|int8_bfloat16|int8_float32|int16|float16|bfloat16|float32)$ ]] || die "RECHENART unbekannt: $RECHENART"
[[ "$MINDEST_FREI_GIB" =~ ^[0-9]+$ ]] || die "MINDEST_FREI_GIB ist eine ganze Zahl"
[[ "$WARTEN_S" =~ ^[1-9][0-9]*$ ]] || die "WARTEN_S ist eine ganze Zahl"
[[ -z "$SPEICHER_GRENZE_GIB" || "$SPEICHER_GRENZE_GIB" =~ ^[1-9][0-9]*$ ]] || die "SPEICHER_GRENZE_GIB ist leer oder eine ganze Zahl"
NUTZER="${NUTZER:-$(id -u):$(id -g)}"
[[ "$NUTZER" =~ ^[0-9]+:[0-9]+$ ]] || die "NUTZER ist uid:gid"
[[ "${NUTZER%%:*}" != 0 ]] || die "Der Container läuft nicht als root. Starten Sie das Skript als normaler Nutzer (Mitglied der Gruppe docker) oder setzen Sie NUTZER=1000:1000"
NEU=0
case "${1:-}" in
  "") ;;
  neu) NEU=1 ;;
  -h|--help|hilfe) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
  *) die "unbekanntes Argument: $1 (erlaubt: neu, hilfe)" ;;
esac

# ---- Hilfen ----------------------------------------------------------------------------------------------------
laeuft() { [[ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" == true ]]; }

# Lädt jede Datei der Liste aus der festen Revision und prüft danach alle SHA-256-Summen.
# Die Liste selbst ist mit ihrem Hash festgehalten (derselbe Wert steht in rezept.json unter quellen[].sha256).
revision_laden() {
  local repo=$1 revision=$2 liste="$PWD/$3" liste_sha=$4 ziel=$5 pfad stempel
  [[ "$(sha256sum "$liste" | cut -d' ' -f1)" == "$liste_sha" ]] || die "$3 wurde verändert (Hash passt nicht zum Rezept)"
  mkdir -p "$ziel"
  local -a auth=(); [[ -n "${HF_TOKEN:-}" ]] && auth=(-H "Authorization: Bearer $HF_TOKEN")
  while read -r _ pfad; do
    [[ "$pfad" != /* && "$pfad" != *..* ]] || die "unzulässiger Pfad in $3: $pfad"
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
  (cd "$ziel" && sha256sum --quiet -c "$liste") || die "Prüfsumme falsch in $ziel: Datei löschen und neu starten"
  printf '%s' "$stempel" > "$ziel/.geprueft"
}

# Eine Sekunde Stille als WAV (16 kHz, mono, 16 bit) für die Probeanfrage.
stille_wav() {
  printf 'RIFF\x24\x7d\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80\x3e\x00\x00\x00\x7d\x00\x00\x02\x00\x10\x00data\x00\x7d\x00\x00'
  head -c 32000 /dev/zero
}

# ---- Befehl ----------------------------------------------------------------------------------------------------
UMGEBUNG=(-e HOME=/work -e XDG_CACHE_HOME=/work/.cache -e HF_HUB_CACHE=/models/m -e HF_HUB_OFFLINE=1
          -e ENABLE_UI=false -e LOG_LEVEL=info -e STT_MODEL_TTL=-1 -e "WHISPER__COMPUTE_TYPE=$RECHENART"
          -e DO_NOT_TRACK=1 -e HF_HUB_DISABLE_TELEMETRY=1 -e GRADIO_ANALYTICS_ENABLED=False)
GRENZE=(); [[ -n "$SPEICHER_GRENZE_GIB" ]] && GRENZE=(--memory "${SPEICHER_GRENZE_GIB}g" --memory-swap "${SPEICHER_GRENZE_GIB}g")
docker_befehl() {
  printf '%s\0' docker run -d --name "$NAME" \
    --network "$NETZ" --user "$NUTZER" --cap-drop ALL --security-opt no-new-privileges \
    --read-only --tmpfs /tmp:rw,size=512m --pids-limit 1024 \
    ${GRENZE[@]+"${GRENZE[@]}"} --gpus all "${UMGEBUNG[@]}" -v "$CACHE_DIR:/models/m:ro" -v "$ARBEIT_DIR:/work:rw" \
    "$ABBILD"
}

if (( DRY )); then
  log "DRY_RUN: es wird nichts geladen oder gestartet"
  mapfile -d '' befehl < <(docker_befehl)
  printf '%q ' "${befehl[@]}"; echo
  exit 0
fi

# ---- 1. Voraussetzungen ----------------------------------------------------------------------------------------
for b in docker curl sha256sum; do command -v "$b" >/dev/null || die "$b fehlt"; done
docker info >/dev/null 2>&1 || die "Docker antwortet nicht (Nutzer in der Gruppe docker?)"
docker info 2>/dev/null | grep -qi nvidia || log "Hinweis: Docker nennt keine NVIDIA-Laufzeit; --gpus all kann scheitern"
mkdir -p "$DATEN_DIR"
exec 8>"$DATEN_DIR/.$KENNUNG.lock"
flock -n 8 || die "ein anderes start.sh für $KENNUNG läuft schon"
if laeuft; then
  if (( NEU )); then ./stop.sh; else
    log "$NAME läuft schon. Neu starten: ./start.sh neu, anhalten: ./stop.sh"
    exit 0
  fi
fi

# ---- 2. Modell im Cache-Aufbau von Hugging Face ----------------------------------------------------------------
revision_laden "$MODELL_REPO" "$MODELL_REVISION" "$MODELL_LISTE" "$MODELL_LISTE_SHA256" "$MODELL_DIR"
mkdir -p "$REPO_DIR/refs"
printf '%s' "$MODELL_REVISION" > "$REPO_DIR/refs/main"

# ---- 3. Abbild (nur per Digest) --------------------------------------------------------------------------------
docker image inspect "$ABBILD" >/dev/null 2>&1 || docker pull "$ABBILD"

# ---- 4. Speicher, Netz, Start ----------------------------------------------------------------------------------
frei=$(awk '/^MemAvailable:/ { print int($2 / 1048576) }' /proc/meminfo)
if (( frei < MINDEST_FREI_GIB )); then
  [[ "${SPEICHER_PRUEFEN:-1}" == 0 ]] || die "nur $frei GiB frei, gebraucht rund $MINDEST_FREI_GIB GiB (SPEICHER_PRUEFEN=0 startet trotzdem)"
  log "Warnung: nur $frei GiB frei"
fi
docker network inspect "$NETZ" >/dev/null 2>&1 || docker network create --internal "$NETZ" >/dev/null
docker rm -f "$NAME" >/dev/null 2>&1 || true
mkdir -p "$ARBEIT_DIR/.cache"
mapfile -d '' befehl < <(docker_befehl)
"${befehl[@]}" >/dev/null
IP=$(docker inspect -f "{{(index .NetworkSettings.Networks \"$NETZ\").IPAddress}}" "$NAME")
URL="http://$IP:$PORT"

# ---- 5. Warten und Probe ---------------------------------------------------------------------------------------
log "warte auf die Engine"
beginn=$SECONDS
until curl -sf --max-time 5 "$URL/health" >/dev/null 2>&1; do
  laeuft || { docker logs --tail 40 "$NAME" >&2 || true; die "Die Engine hat sich beendet"; }
  (( SECONDS - beginn < WARTEN_S )) || die "nach $WARTEN_S s nicht bereit; sie läuft weiter: docker logs -f $NAME"
  sleep 2
done
log "bereit nach $((SECONDS - beginn)) s; die Probe lädt das Modell in den Speicher"
antwort=$(stille_wav | curl -s --max-time 600 "$URL/v1/audio/transcriptions" \
  -F "model=$MODELL_REPO" -F language=de -F "file=@-;filename=stille.wav;type=audio/wav" || true)
[[ "$antwort" == *'"text"'* ]] || die "Probeanfrage ohne Antwort ($antwort); die Engine läuft weiter: docker logs -f $NAME"
cat <<EOF

  Diktat mit $MODELL_REPO läuft.
    Schnittstelle  $URL/v1/audio/transcriptions   (OpenAI-kompatibel, Modell: $MODELL_REPO)
    Netz           $NETZ (intern, nur von diesem Rechner aus erreichbar)
    Protokoll      docker logs -f $NAME
    Anhalten       ./stop.sh

EOF
