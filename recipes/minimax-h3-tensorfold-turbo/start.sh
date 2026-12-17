#!/usr/bin/env bash
# Startet MiniMax H3 Video + Audio (TensorFold CUDA Turbo 8-Step) direkt mit tf-h3-video serve (CUDA sm_121a, ohne Python).
# Bietet OpenAI /v1/videos/generations, /v1/models und /health (H.264 + 32 kHz Stereo AAC MP4).
#
#   ./start.sh            Lizenz prüfen, Modelle laden & prüfen, Abbild bauen (einmalig), Server starten & testen
#   ./start.sh neu        erst anhalten, dann neu starten
#   ./stop.sh             anhalten
#   DRY_RUN=1 ./start.sh  nur den docker-Befehl zeigen; lädt, baut und startet nichts
#
# Einstellungen über die Umgebung:
#   LIZENZ_ANGENOMMEN (minimax-h3-community-2026, sonst zeigt das Skript die Modelllizenz)
#   MINDEST_FREI_GIB (40), SPEICHER_GRENZE_GIB (leer = keine cgroup-Grenze), WARTEN_S (300)
#   DATEN_DIR (~/.local/share/nextgen-lab), ABBILD (eigenes repo@sha256:… oder sha256:…)
#
# Schutzrahmen: internes Docker-Netz ohne Weg nach außen, kein root im Container, --cap-drop ALL,
# no-new-privileges, Dateisystem schreibgeschützt bis auf /work und /tmp, Modelle nur lesbar.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

# ---- Rezept (fest) ---------------------------------------------------------------------------------------------
KENNUNG=video-minimax-h3-tf-turbo
MODELL_REPO=FastVideo/FastVideo-FastH3-8-Step-V2-NVFP4-Comfy
MODELL_REVISION=994a40beb8c8f15739e4f0fad96aec101bb7123c
MODELL_LISTE=pruefsummen/modell.sha256
MODELL_LISTE_SHA256=8f0601d4db5908be9ca83570de896102057402f6b4e0631ec06be861128f64c7

TOK_REPO=MiniMaxAI/MiniMax-H3
TOK_REVISION=12253298adb81e36757eabebb81d2ba1c0cc70cc
TOK_LISTE=pruefsummen/tokenizer.sha256
TOK_LISTE_SHA256=5404e89531b788634b86005978c809fa1d808e654965405de2b2b48e8d441c21

TENSORFOLD_REPO=https://github.com/lailab-laihub/TensorFold.git
TENSORFOLD_COMMIT=91012c57215727f44760432e535a58a4ae2cf4ce
REZEPT_DIGEST=sha256:0000000000000000000000000000000000000000000000000000000000000000
BAU_NAME="lab-minimax-h3-tensorfold:${TENSORFOLD_COMMIT:0:7}"
PORT=8000
LIZENZ_KENNUNG=minimax-h3-community-2026
LIZENZ_DATEI=lizenzen/LICENSE-MINIMAX-H3-COMMUNITY.txt
LIZENZ_SHA256=59b99642b95ea21630e311198ddbfffbfe05aadba0c2f5d884cbdf4efcc90f44
LIZENZ_URL="https://huggingface.co/$TOK_REPO/blob/$TOK_REVISION/LICENSE"

# ---- Einstellungen ---------------------------------------------------------------------------------------------
MINDEST_FREI_GIB="${MINDEST_FREI_GIB:-40}"
SPEICHER_GRENZE_GIB="${SPEICHER_GRENZE_GIB:-}"
WARTEN_S="${WARTEN_S:-300}"
DATEN_DIR="${DATEN_DIR:-$HOME/.local/share/nextgen-lab}"
ABBILD="${ABBILD:-}"
DRY=0; [[ "${DRY_RUN:-0}" == 1 ]] && DRY=1

NAME="lab-$KENNUNG"
NETZ="lab-$KENNUNG"
MODELL_DIR="$DATEN_DIR/modelle/$MODELL_REPO/$MODELL_REVISION"
TOK_DIR="$DATEN_DIR/modelle/$TOK_REPO/$TOK_REVISION"
ARBEIT_DIR="$DATEN_DIR/arbeit/$KENNUNG"

log() { printf '[%s] %s\n' "$KENNUNG" "$*"; }
die() { printf '[%s] FEHLER: %s\n' "$KENNUNG" "$*" >&2; exit 1; }

# ---- Eingaben prüfen -------------------------------------------------------------------------------------------
[[ "$MINDEST_FREI_GIB" =~ ^[0-9]+$ ]] || die "MINDEST_FREI_GIB ist eine ganze Zahl"
[[ "$WARTEN_S" =~ ^[1-9][0-9]*$ ]] || die "WARTEN_S ist eine ganze Zahl"
[[ -z "$SPEICHER_GRENZE_GIB" || "$SPEICHER_GRENZE_GIB" =~ ^[1-9][0-9]*$ ]] || die "SPEICHER_GRENZE_GIB ist leer oder eine ganze Zahl"
[[ -z "$ABBILD" || "$ABBILD" =~ ^[a-z0-9][a-z0-9._/:-]*@sha256:[0-9a-f]{64}$ || "$ABBILD" =~ ^sha256:[0-9a-f]{64}$ ]] \
  || die "ABBILD nur mit Digest: repo@sha256:… oder sha256:…"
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
  [[ "$(sha256sum "$LIZENZ_DATEI" | cut -d' ' -f1)" == "$LIZENZ_SHA256" ]] || die "$LIZENZ_DATEI wurde verändert"
  [[ "${LIZENZ_ANGENOMMEN:-}" == "$LIZENZ_KENNUNG" ]] && return
  cat <<EOF

  Das Modell MiniMax H3 steht unter dem MiniMax H3 Community License Agreement:
    Lizenztext    $LIZENZ_DATEI
    Modellkarte   $LIZENZ_URL
    Hinweis       Gebietsbeschränkte Lizenz (EU, UK, Republik Korea und USA ausgeschlossen ohne separate Freigabe über api@minimax.io).

  Wenn Sie die Lizenz annehmen und im anwendbaren Gebiet/mit Freigabe nutzen, starten Sie erneut mit:
    LIZENZ_ANGENOMMEN=$LIZENZ_KENNUNG ./start.sh

EOF
  exit 3
}

abbild_bauen() {
  log "baue $BAU_NAME lokal aus $TENSORFOLD_REPO@${TENSORFOLD_COMMIT:0:7}"
  DOCKER_BUILDKIT=1 docker build \
    --build-arg "TENSORFOLD_REPO=$TENSORFOLD_REPO" \
    --build-arg "TENSORFOLD_REF=$TENSORFOLD_COMMIT" \
    -t "$BAU_NAME" -f bau/Dockerfile .
}

probe() {
  local antwort
  antwort=$(curl -sf --max-time 240 "http://$IP:$PORT/v1/videos/generations" \
    -H 'Content-Type: application/json' \
    -d '{"prompt":"A red fox walking gently across fresh snow in morning sunlight.","width":768,"height":448,"frames":22,"steps":8,"seed":42,"response_format":"b64_json"}') \
    || die "Probe fehlgeschlagen: docker logs -f $NAME"
  [[ "$antwort" == *'"b64_json"'* ]] || die "Probe gab kein b64_json zurück"
  log "Probe fertig nach $((SECONDS - beginn)) s, Ergebnis unter $ARBEIT_DIR/output/lab/"
}

# ---- Befehl ----------------------------------------------------------------------------------------------------
UMGEBUNG=(
  -e HOME=/work
  -e DO_NOT_TRACK=1
)
GRENZE=(); [[ -n "$SPEICHER_GRENZE_GIB" ]] && GRENZE=(--memory "${SPEICHER_GRENZE_GIB}g" --memory-swap "${SPEICHER_GRENZE_GIB}g")

docker_befehl() {
  printf '%s\0' docker run -d --name "$NAME" \
    --network "$NETZ" --user "$NUTZER" --cap-drop ALL --security-opt no-new-privileges \
    --read-only --tmpfs /tmp:rw,size=4g --shm-size 1g --pids-limit 4096 \
    ${GRENZE[@]+"${GRENZE[@]}"} --gpus all "${UMGEBUNG[@]}" \
    -v "$MODELL_DIR:/models/m:ro" \
    -v "$TOK_DIR:/models/tok:ro" \
    -v "$ARBEIT_DIR:/work:rw" \
    "$1" \
    serve --arm turbo-fasth3 --host 0.0.0.0 --port "$PORT" --name minimax-h3-turbo \
    --dit /models/m/diffusion_models/fastvideo_fasth3_8step_v2_pruned_nvfp4.safetensors \
    --te /models/m/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
    --tok /models/tok/FL2VA/tokenizer/tokenizer.json \
    --vvae /models/m/vae/minimax_h3_video_vae_fp16.safetensors \
    --avae /models/m/vae/minimax_h3_audio_vae_fp32.safetensors \
    --model-root /models/m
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

# ---- 2. Modelle laden & prüfen ---------------------------------------------------------------------------------
revision_laden "$MODELL_REPO" "$MODELL_REVISION" "$MODELL_LISTE" "$MODELL_LISTE_SHA256" "$MODELL_DIR"
revision_laden "$TOK_REPO" "$TOK_REVISION" "$TOK_LISTE" "$TOK_LISTE_SHA256" "$TOK_DIR"

# ---- 3. Abbild bauen oder nutzen -------------------------------------------------------------------------------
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
(( frei >= MINDEST_FREI_GIB )) || {
  [[ "${SPEICHER_PRUEFEN:-1}" == 0 ]] || die "nur $frei GiB frei, gebraucht rund $MINDEST_FREI_GIB GiB"
  log "Warnung: nur $frei GiB frei"
}
docker network inspect "$NETZ" >/dev/null 2>&1 || docker network create --internal "$NETZ" >/dev/null
docker rm -f "$NAME" >/dev/null 2>&1 || true
mkdir -p "$ARBEIT_DIR"
mapfile -d '' befehl < <(docker_befehl "$START_ABBILD")
"${befehl[@]}" >/dev/null
IP=$(docker inspect -f "{{(index .NetworkSettings.Networks \"$NETZ\").IPAddress}}" "$NAME")

# ---- 5. Warten & Probe -----------------------------------------------------------------------------------------
log "warte auf $NAME ($IP:$PORT)"
beginn=$SECONDS
until curl -sf --max-time 5 "http://$IP:$PORT/health" >/dev/null 2>&1; do
  laeuft || { docker logs --tail 40 "$NAME" >&2 || true; die "Der Container hat sich beendet"; }
  (( SECONDS - beginn < WARTEN_S )) || die "nach $WARTEN_S s nicht bereit; Protokoll: docker logs -f $NAME"
  sleep 2
done
log "bereit nach $((SECONDS - beginn)) s"
probe
cat <<EOF

  MiniMax H3 Video + Audio (TensorFold CUDA Turbo 8-Step) läuft.
    Generierung    http://$IP:$PORT/v1/videos/generations
    Modelle/Health http://$IP:$PORT/v1/models , /health
    Netz           $NETZ (intern, nur von diesem Rechner aus erreichbar)
    Protokoll      docker logs -f $NAME
    Anhalten       ./stop.sh

EOF
