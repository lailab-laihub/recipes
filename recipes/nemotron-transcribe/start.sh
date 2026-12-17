#!/usr/bin/env bash
# Startet Diktat mit NVIDIA Nemotron 3.5 Transcribe (30B-A4B NVFP4) über TensorFold + Dual-Protokoll-Gateway.
# Bietet gleichzeitig /v1/audio/transcriptions (OpenAI Whisper, jedes Audioformat via ffmpeg)
# und /v1/chat/completions (LAI `nemotron-audio` / vLLM-kompatibel).
#
#   ./start.sh            Lizenz bestätigen, Modell laden & prüfen, Abbild bauen (einmalig), starten & testen
#   ./start.sh neu        erst anhalten, dann neu starten
#   ./stop.sh             anhalten
#   DRY_RUN=1 ./start.sh  nur den docker-Befehl zeigen; lädt, baut und startet nichts
#
# Einstellungen über die Umgebung:
#   LIZENZ_ANGENOMMEN (openmdw-1.1, sonst zeigt das Skript die Modelllizenz),
#   KONTEXT (65536), PARALLEL (4), HEAD_FP8 (1 = schneller FP8-lm_head, 0 = Checkpoint-Exact BF16-lm_head),
#   DRAFT_COVERAGE (1 = automatischer Voll-Vokabular-Draft für Deutsch/Mehrsprachigkeit),
#   SPEICHER_RESERVE_GIB (4), PROMPT_CACHE_GIB (2), MINDEST_FREI_GIB (28),
#   SPEICHER_GRENZE_GIB (leer = keine cgroup-Grenze), DATEN_DIR (~/.local/share/nextgen-lab),
#   WARTEN_S (600), ABBILD (eigenes Abbild repo@sha256:… oder sha256:…, sonst baut start.sh lokal),
#   HF_TOKEN (nur falls Hugging Face es verlangt; wird nie ausgegeben)
#
# Schutzrahmen: internes Docker-Netz ohne Weg nach außen, kein root im Container, --cap-drop ALL,
# no-new-privileges, Dateisystem schreibgeschützt bis auf /work und /tmp, Modell nur lesbar.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

# ---- Rezept (fest) ---------------------------------------------------------------------------------------------
KENNUNG=diktat-nemotron-transcribe
MODELL_REPO=nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4
MODELL_REVISION=66c6adc4020179567074d0399cda2a4eeb2bb347
MODELL_LISTE=pruefsummen/modell.sha256
MODELL_LISTE_SHA256=c72b225146b1f7c768e16a793f4710a7b34b6d5fe7c142ae952e0eabf3e694e3
TENSORFOLD_REPO=https://github.com/lailab-laihub/TensorFold.git
TENSORFOLD_COMMIT=294f893695205c007b504a6e2bf55f12f9f51161
REZEPT_DIGEST=sha256:0000000000000000000000000000000000000000000000000000000000000000
BAU_NAME="lab-nemotron-transcribe-tensorfold:${TENSORFOLD_COMMIT:0:7}-cu130"
PORT=8000
LIZENZ_KENNUNG=openmdw-1.1
LIZENZ_SHA256=18c3a96fd1ee779263aa9210e3d962d5899511890254f3f3efd70ece81d89866
LIZENZ_URL="https://huggingface.co/$MODELL_REPO/blob/$MODELL_REVISION/LICENSE"

# ---- Einstellungen ---------------------------------------------------------------------------------------------
KONTEXT="${KONTEXT:-65536}"
PARALLEL="${PARALLEL:-4}"
HEAD_FP8="${HEAD_FP8:-1}"
DRAFT_COVERAGE="${DRAFT_COVERAGE:-1}"
SPEICHER_RESERVE_GIB="${SPEICHER_RESERVE_GIB:-4}"
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-2}"
MINDEST_FREI_GIB="${MINDEST_FREI_GIB:-28}"
SPEICHER_GRENZE_GIB="${SPEICHER_GRENZE_GIB:-}"
WARTEN_S="${WARTEN_S:-600}"
DATEN_DIR="${DATEN_DIR:-$HOME/.local/share/nextgen-lab}"
ABBILD="${ABBILD:-}"
DRY=0; [[ "${DRY_RUN:-0}" == 1 ]] && DRY=1

NAME="lab-$KENNUNG"
NETZ="lab-$KENNUNG"
MODELL_DIR="$DATEN_DIR/modelle/$MODELL_REPO/$MODELL_REVISION"
ARBEIT_DIR="$DATEN_DIR/arbeit/$KENNUNG"

log() { printf '[%s] %s\n' "$KENNUNG" "$*"; }
die() { printf '[%s] FEHLER: %s\n' "$KENNUNG" "$*" >&2; exit 1; }

# ---- Eingaben prüfen -------------------------------------------------------------------------------------------
[[ "$KONTEXT" =~ ^[1-9][0-9]*$ ]] || die "KONTEXT ist eine ganze Zahl"
[[ "$PARALLEL" =~ ^[1-9][0-9]*$ ]] || die "PARALLEL ist eine ganze Zahl"
[[ "$HEAD_FP8" == 0 || "$HEAD_FP8" == 1 ]] || die "HEAD_FP8 ist 0 oder 1"
[[ "$DRAFT_COVERAGE" == 0 || "$DRAFT_COVERAGE" == 1 ]] || die "DRAFT_COVERAGE ist 0 oder 1"
[[ "$SPEICHER_RESERVE_GIB" =~ ^[0-9]+$ ]] || die "SPEICHER_RESERVE_GIB ist eine ganze Zahl"
[[ "$PROMPT_CACHE_GIB" =~ ^[0-9]+$ ]] || die "PROMPT_CACHE_GIB ist eine ganze Zahl"
[[ "$MINDEST_FREI_GIB" =~ ^[0-9]+$ ]] || die "MINDEST_FREI_GIB ist eine ganze Zahl"
[[ "$WARTEN_S" =~ ^[1-9][0-9]*$ ]] || die "WARTEN_S ist eine ganze Zahl"
[[ -z "$SPEICHER_GRENZE_GIB" || "$SPEICHER_GRENZE_GIB" =~ ^[1-9][0-9]*$ ]] || die "SPEICHER_GRENZE_GIB ist leer oder eine ganze Zahl"
[[ -z "$ABBILD" || "$ABBILD" =~ ^[a-z0-9][a-z0-9._/:-]*@sha256:[0-9a-f]{64}$ || "$ABBILD" =~ ^sha256:[0-9a-f]{64}$ ]] \
  || die "ABBILD nur mit Digest: repo@sha256:… oder sha256:… (Abbild-ID)"
NUTZER="${NUTZER:-$(id -u):$(id -g)}"
[[ "$NUTZER" =~ ^[0-9]+:[0-9]+$ ]] || die "NUTZER ist uid:gid"
[[ "${NUTZER%%:*}" != 0 ]] || die "Der Container läuft nicht als root. Setzen Sie NUTZER=uid:gid != 0"
NEU=0
case "${1:-}" in
  "") ;;
  neu) NEU=1 ;;
  -h|--help|hilfe) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
  *) die "unbekanntes Argument: $1 (erlaubt: neu, hilfe)" ;;
esac

# ---- Hilfen ----------------------------------------------------------------------------------------------------
laeuft() { [[ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" == true ]]; }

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
  (cd "$ziel" && sha256sum --quiet -c "$liste") || die "Prüfsumme falsch in $ziel"
  printf '%s' "$stempel" > "$ziel/.geprueft"
}

lizenz_annehmen() {
  [[ "${LIZENZ_ANGENOMMEN:-}" == "$LIZENZ_KENNUNG" ]] && return
  cat <<EOF

  NVIDIA Nemotron 3.5 Transcribe 30B-A4B steht unter dem NVIDIA OpenMDW License Agreement v1.1.
    Volltext      $LIZENZ_URL
    SHA-256       $LIZENZ_SHA256 (lizenzen/OpenMDW-1.1.txt)

  Wenn Sie die Lizenz annehmen, starten Sie erneut mit:
    LIZENZ_ANGENOMMEN=$LIZENZ_KENNUNG ./start.sh

EOF
  exit 3
}

abbild_bauen() {
  log "baue $BAU_NAME aus $TENSORFOLD_REPO@$TENSORFOLD_COMMIT (einmalig)"
  DOCKER_BUILDKIT=1 docker build -f bau/Dockerfile \
    --build-arg "TENSORFOLD_REPO=$TENSORFOLD_REPO" \
    --build-arg "TENSORFOLD_REF=$TENSORFOLD_COMMIT" \
    -t "$BAU_NAME" .
}

stille_wav() {
  python3 - <<'PY'
import sys, struct
sr, dur = 16000, 1
data = b"\x00\x00" * (sr * dur)
hdr = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(data), b"WAVE", b"fmt ", 16, 1, 1, sr, sr * 2, 2, 16, b"data", len(data))
sys.stdout.buffer.write(hdr + data)
PY
}

# ---- Befehl ----------------------------------------------------------------------------------------------------
UMGEBUNG=(
  -e HOME=/work
  -e XDG_CACHE_HOME=/work/.cache
  -e MODEL_DIR=/models/m
  -e MODEL_NAME=transkription
  -e "CONTEXT=$KONTEXT"
  -e "PARALLEL=$PARALLEL"
  -e "TENSORFOLD_MEMORY_RESERVE_GIB=$SPEICHER_RESERVE_GIB"
  -e "PROMPT_CACHE_GIB=$PROMPT_CACHE_GIB"
  -e "TF_NEMOTRON_HEAD_FP8=$HEAD_FP8"
  -e "TF_NEMOTRON_SALM_DRAFT_COVERAGE=$DRAFT_COVERAGE"
  -e HF_HUB_OFFLINE=1
  -e DO_NOT_TRACK=1
)
GRENZE=(); [[ -n "$SPEICHER_GRENZE_GIB" ]] && GRENZE=(--memory "${SPEICHER_GRENZE_GIB}g" --memory-swap "${SPEICHER_GRENZE_GIB}g")
docker_befehl() {
  printf '%s\0' docker run -d --name "$NAME" \
    --network "$NETZ" --user "$NUTZER" --cap-drop ALL --security-opt no-new-privileges \
    --read-only --tmpfs /tmp:rw,size=2g --shm-size 1g --pids-limit 4096 \
    ${GRENZE[@]+"${GRENZE[@]}"} --gpus all "${UMGEBUNG[@]}" \
    -v "$MODELL_DIR:/models/m:ro" -v "$ARBEIT_DIR:/work:rw" \
    "$1"
}

if (( DRY )); then
  log "DRY_RUN: es wird nichts geladen, gebaut oder gestartet"
  mapfile -d '' befehl < <(docker_befehl "${ABBILD:-$BAU_NAME}")
  printf '%q ' "${befehl[@]}"; echo
  exit 0
fi

# ---- 1. Voraussetzungen und Lizenz -----------------------------------------------------------------------------
lizenz_annehmen
for b in docker curl sha256sum; do command -v "$b" >/dev/null || die "$b fehlt"; done
command -v python3 >/dev/null || die "python3 fehlt"
docker info >/dev/null 2>&1 || die "Docker antwortet nicht"
mkdir -p "$DATEN_DIR"
exec 8>"$DATEN_DIR/.$KENNUNG.lock"
flock -n 8 || die "ein anderes start.sh für $KENNUNG läuft schon"
if laeuft; then
  if (( NEU )); then ./stop.sh; else
    log "$NAME läuft schon. Neu starten: ./start.sh neu, anhalten: ./stop.sh"
    exit 0
  fi
fi

# ---- 2. Modell -------------------------------------------------------------------------------------------------
revision_laden "$MODELL_REPO" "$MODELL_REVISION" "$MODELL_LISTE" "$MODELL_LISTE_SHA256" "$MODELL_DIR"
[[ "$(sha256sum "$MODELL_DIR/LICENSE" | cut -d' ' -f1)" == "$LIZENZ_SHA256" ]] || die "LICENSE des Modells stimmt nicht überein"

# ---- 3. Abbild -------------------------------------------------------------------------------------------------
if [[ -n "$ABBILD" ]]; then
  docker image inspect "$ABBILD" >/dev/null 2>&1 || docker pull "$ABBILD"
  START_ABBILD="$ABBILD"
else
  docker image inspect "$BAU_NAME" >/dev/null 2>&1 || abbild_bauen
  START_ABBILD=$(docker image inspect -f '{{.Id}}' "$BAU_NAME")
  [[ "$START_ABBILD" == "$REZEPT_DIGEST" ]] || log "Abbild-ID $START_ABBILD (Digest nach dem ersten Bau festhalten)"
fi

# ---- 4. Speicher, Netz, Start ----------------------------------------------------------------------------------
frei=$(awk '/^MemAvailable:/ { print int($2 / 1048576) }' /proc/meminfo)
if (( frei < MINDEST_FREI_GIB )); then
  [[ "${SPEICHER_PRUEFEN:-1}" == 0 ]] || die "nur $frei GiB frei, gebraucht rund $MINDEST_FREI_GIB GiB"
  log "Warnung: nur $frei GiB frei"
fi
docker network inspect "$NETZ" >/dev/null 2>&1 || docker network create --internal "$NETZ" >/dev/null
docker rm -f "$NAME" >/dev/null 2>&1 || true
mkdir -p "$ARBEIT_DIR/.cache"
mapfile -d '' befehl < <(docker_befehl "$START_ABBILD")
"${befehl[@]}" >/dev/null
IP=$(docker inspect -f "{{(index .NetworkSettings.Networks \"$NETZ\").IPAddress}}" "$NAME")
URL="http://$IP:$PORT"

# ---- 5. Warten und Probe ---------------------------------------------------------------------------------------
log "warte auf TensorFold + Gateway (~15 s)"
beginn=$SECONDS
until curl -sf --max-time 5 "$URL/health" >/dev/null 2>&1; do
  laeuft || { docker logs --tail 40 "$NAME" >&2 || true; die "Die Engine hat sich beendet"; }
  (( SECONDS - beginn < WARTEN_S )) || die "nach $WARTEN_S s nicht bereit"
  sleep 1
done
log "bereit nach $((SECONDS - beginn)) s; prüfe OpenAI /v1/audio/transcriptions"
antwort=$(stille_wav | curl -s --max-time 120 "$URL/v1/audio/transcriptions" \
  -F "model=transkription" -F language=de -F "file=@-;filename=stille.wav;type=audio/wav" || true)
[[ "$antwort" == *'"text"'* ]] || die "Probeanfrage ohne Textantwort ($antwort)"
cat <<EOF

  Nemotron 3.5 Transcribe (TensorFold) läuft.
    OpenAI Whisper   $URL/v1/audio/transcriptions   (alle Formate via ffmpeg)
    LAI / vLLM Chat  $URL/v1/chat/completions       (nemotron-audio kompatibel)
    Netz             $NETZ (intern, nur von diesem Rechner aus erreichbar)
    Anhalten         ./stop.sh

EOF
