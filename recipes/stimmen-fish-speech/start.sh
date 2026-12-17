#!/usr/bin/env bash
# Startet Fish Audio Drama 3 über TensorFold (feat/drama3-gb10-optimized) mit /v1/audio/speech & VoiceCache.
#
#   ./start.sh            Lizenz prüfen, Modell laden & prüfen, Abbild bauen (einmalig), Server starten & testen
#   ./start.sh neu        erst anhalten, dann neu starten
#   ./stop.sh             anhalten; Modell, Abbild und Referenzstimmen bleiben
#   DRY_RUN=1 ./start.sh  nur den docker-Befehl zeigen; lädt, baut und startet nichts
#
# Einstellungen über die Umgebung:
#   LIZENZ_ANGENOMMEN (fish-audio-community-1.0, sonst zeigt das Skript die Lizenz)
#   DENSE_FP8 (all = Dense- & Audio-Tower-FP8, 0 = deaktiviert), PREFILL_ROWS (128), REFERENCE_CACHE (16)
#   PARALLEL (4), SPEICHER_RESERVE_GIB (4), MINDEST_FREI_GIB (46), SPEICHER_GRENZE_GIB (leer)
#   WARTEN_S (300), DATEN_DIR (~/.local/share/nextgen-lab), ABBILD (repo@sha256:… oder sha256:…)
#
# Schutzrahmen: internes Docker-Netz ohne Weg nach außen, kein root im Container, --cap-drop ALL,
# no-new-privileges, Dateisystem schreibgeschützt bis auf /work und /tmp, Modell nur lesbar.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

# ---- Rezept (fest) ---------------------------------------------------------------------------------------------
KENNUNG=stimmen-fish-speech
MODELL_REPO=fishaudio/drama-3
MODELL_REVISION=78e5ab79e49aa9a25abe8799eff2c4d73a1c3216
MODELL_LISTE=pruefsummen/modell.sha256
MODELL_LISTE_SHA256=141023ae2dce312f700b958f9747fd6a6c6fd32813b4428b2b1e4866b270fef0
TENSORFOLD_REPO=https://github.com/lailab-laihub/TensorFold.git
TENSORFOLD_COMMIT=d51c958b72a74fc1fc37f00c7727168d0a298c0f
REZEPT_DIGEST=sha256:0000000000000000000000000000000000000000000000000000000000000000
BAU_NAME="lab-drama-3-tensorfold:${TENSORFOLD_COMMIT:0:7}-cu130"
PORT=8000
LIZENZ_KENNUNG=fish-audio-community-1.0
LIZENZ_SHA256=733a32442087acbda12ecafe8e71eb8ee5890c89b50ce7ac4ea3777faa3c823e
LIZENZ_URL="https://huggingface.co/$MODELL_REPO/blob/$MODELL_REVISION/LICENSE"

# ---- Einstellungen ---------------------------------------------------------------------------------------------
DENSE_FP8="${DENSE_FP8:-all}"
PREFILL_ROWS="${PREFILL_ROWS:-128}"
REFERENCE_CACHE="${REFERENCE_CACHE:-16}"
PARALLEL="${PARALLEL:-4}"
SPEICHER_RESERVE_GIB="${SPEICHER_RESERVE_GIB:-4}"
MINDEST_FREI_GIB="${MINDEST_FREI_GIB:-46}"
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

# ---- Eingaben prüfen -------------------------------------------------------------------------------------------
[[ "$DENSE_FP8" == all || "$DENSE_FP8" == 0 || "$DENSE_FP8" == 1 ]] || die "DENSE_FP8 ist all, 1 oder 0"
[[ "$PREFILL_ROWS" =~ ^[1-9][0-9]*$ ]] || die "PREFILL_ROWS ist eine ganze Zahl"
[[ "$REFERENCE_CACHE" =~ ^[0-9]+$ ]] || die "REFERENCE_CACHE ist eine ganze Zahl"
[[ "$PARALLEL" =~ ^[1-9][0-9]*$ ]] && (( PARALLEL <= 16 )) || die "PARALLEL ist 1 bis 16, nicht $PARALLEL"
[[ "$SPEICHER_RESERVE_GIB" =~ ^[0-9]+$ ]] || die "SPEICHER_RESERVE_GIB ist eine ganze Zahl"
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
  (cd "$ziel" && sha256sum --quiet -c "$liste") || die "Prüfsumme falsch in $ziel: Datei löschen und neu starten"
  printf '%s' "$stempel" > "$ziel/.geprueft"
}

lizenz_annehmen() {
  [[ "${LIZENZ_ANGENOMMEN:-}" == "$LIZENZ_KENNUNG" ]] && return
  cat <<EOF

  Fish Audio Drama 3 steht unter der Fish Audio Community License 1.0.
    Volltext      $LIZENZ_URL
    SHA-256       $LIZENZ_SHA256 (lizenzen/LICENSE)
    Hinweis       Gewerbliche Nutzung bei < 500.000 USD Jahresumsatz; sichtbarer Hinweis "Built with Fish Audio".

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

# ---- Befehl ----------------------------------------------------------------------------------------------------
UMGEBUNG=(
  -e HOME=/work
  -e XDG_CACHE_HOME=/work/.cache
  -e "TF_DRAMA_DENSE_FP8=$DENSE_FP8"
  -e "TF_DRAMA_PREFILL_ROWS=$PREFILL_ROWS"
  -e "TF_DRAMA_REFERENCE_CACHE=$REFERENCE_CACHE"
  -e "TENSORFOLD_MEMORY_RESERVE_GIB=$SPEICHER_RESERVE_GIB"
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
    "$1" \
    serve /models/m --host 0.0.0.0 --port "$PORT" \
    --name fishaudio/drama-3 --context 8192 --max-frames 2048 \
    --parallel "$PARALLEL" --no-drafts --prompt-cache-gib 0 --keep-warm 0 \
    --temperature 1.0 --top-p 0.9 --top-k 30 \
    --voices /work/voices --manage-voices --request-voices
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
[[ "$(sha256sum "$MODELL_DIR/LICENSE" | cut -d' ' -f1)" == "$LIZENZ_SHA256" ]] || die "LICENSE des Modells ist nicht die angezeigte Fassung"

# ---- 3. Abbild -------------------------------------------------------------------------------------------------
if [[ -n "$ABBILD" ]]; then
  docker image inspect "$ABBILD" >/dev/null 2>&1 || docker pull "$ABBILD"
  START_ABBILD="$ABBILD"
else
  docker image inspect "$BAU_NAME" >/dev/null 2>&1 || abbild_bauen
  START_ABBILD=$(docker image inspect -f '{{.Id}}' "$BAU_NAME")
  [[ "$START_ABBILD" == "$REZEPT_DIGEST" ]] || log "Abbild-ID $START_ABBILD (Platzhalter in rezept.json)"
fi

# ---- 4. Speicher, Netz, Start ----------------------------------------------------------------------------------
frei=$(awk '/^MemAvailable:/ { print int($2 / 1048576) }' /proc/meminfo)
if (( frei < MINDEST_FREI_GIB )); then
  [[ "${SPEICHER_PRUEFEN:-1}" == 0 ]] || die "nur $frei GiB frei, gebraucht rund $MINDEST_FREI_GIB GiB"
  log "Warnung: nur $frei GiB frei"
fi
docker network inspect "$NETZ" >/dev/null 2>&1 || docker network create --internal "$NETZ" >/dev/null
docker rm -f "$NAME" >/dev/null 2>&1 || true
mkdir -p "$ARBEIT_DIR"/{.cache,voices}
mapfile -d '' befehl < <(docker_befehl "$START_ABBILD")
"${befehl[@]}" >/dev/null
IP=$(docker inspect -f "{{(index .NetworkSettings.Networks \"$NETZ\").IPAddress}}" "$NAME")
URL="http://$IP:$PORT"

# ---- 5. Warten und Probe ---------------------------------------------------------------------------------------
log "warte auf $NAME ($IP:$PORT)"
beginn=$SECONDS
until curl -sf --max-time 5 "$URL/health" >/dev/null 2>&1; do
  laeuft || { docker logs --tail 40 "$NAME" >&2 || true; die "Der Container hat sich beendet"; }
  (( SECONDS - beginn < WARTEN_S )) || die "nach $WARTEN_S s nicht bereit; Protokoll: docker logs -f $NAME"
  sleep 1
done
log "bereit nach $((SECONDS - beginn)) s"
audio=$(curl -sf --max-time 120 "$URL/v1/audio/speech" -H 'Content-Type: application/json' \
  -d '{"model":"fishaudio/drama-3","input":"Guten Tag.","response_format":"wav"}' | wc -c || echo 0)
(( audio > 44 )) || die "Probeanfrage ohne Audio; die Engine läuft weiter: docker logs -f $NAME"
cat <<EOF

  Fish Audio Drama 3 (TensorFold) läuft.
    OpenAI Speech    $URL/v1/audio/speech   (MP3, WAV, Opus, PCM)
    Stimm-Cache      $URL/v1/voices         ($REFERENCE_CACHE VRAM-Slots)
    Netz             $NETZ (intern, nur von diesem Rechner aus erreichbar)
    Anhalten         ./stop.sh

EOF
