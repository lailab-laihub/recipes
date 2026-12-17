#!/usr/bin/env bash
# Startet Qwen Image 2.1 Uncensored (Lossless BF16 + NVFP4/FP8) für DGX Spark (sm_121).
# Bietet ComfyUI (/system_stats, /prompt, /history, /view) & OpenAI (/v1/images/generations, /v1/images/edits).
#
#   ./start.sh            Lizenz prüfen, Modelle laden & prüfen, Abbild bauen (einmalig), Server starten & testen
#   ./start.sh neu        erst anhalten, dann neu starten
#   ./stop.sh             anhalten
#   DRY_RUN=1 ./start.sh  nur den docker-Befehl zeigen; lädt, baut und startet nichts
#
# Einstellungen über die Umgebung:
#   LIZENZ_ANGENOMMEN (qwen-research, sonst zeigt das Skript die Modelllizenz)
#   PRECISION (bf16 = Standard verlustfrei ~31,6 GiB & ~47,2 s; nvfp4_sel = selektives Blackwell FP4 ~29,6 s; nvfp4 = ~26,4 s; fp8_sel = ~35,0 s)
#   TE_PRECISION (bf16 = Standard; fp8 = spart ~6,5 GiB Text-Encoder-Speicher)
#   COMPILE (1 = torch.compile dynamic=True & Cache, 0 = ohne Compile)
#   MINDEST_FREI_GIB (32), SPEICHER_GRENZE_GIB (leer = keine cgroup-Grenze), WARTEN_S (300)
#   DATEN_DIR (~/.local/share/nextgen-lab), ABBILD (eigenes repo@sha256:… oder sha256:…)
#
# Schutzrahmen: internes Docker-Netz ohne Weg nach außen, kein root im Container, --cap-drop ALL,
# no-new-privileges, Dateisystem schreibgeschützt bis auf /work und /tmp, Modelle nur lesbar.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

# ---- Rezept (fest) ---------------------------------------------------------------------------------------------
KENNUNG=bild-qwen-image-21-offen
MODELL_REPO=chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized
MODELL_REVISION=79d823a994650dd1d9ba3222f2950a4cc088570a
MODELL_LISTE=pruefsummen/modell.sha256
MODELL_LISTE_SHA256=f0ed1a0e8f352fee052e7e2e1e5274f30b26c22f17d673ccd5130dd33249e457

TE_REPO=huihui-ai/Huihui-Qwen3-VL-8B-Instruct-abliterated
TE_REVISION=b47a0690b22eaf1d9a63874d967a03781c90f9cf
TE_LISTE=pruefsummen/text_encoder.sha256
TE_LISTE_SHA256=d8b76f31034d10a2f896c010bd0c64450805c1a5a61cc386aba5f6b502039086

VAE_REPO=Qwen/Qwen-Image-2.1
VAE_REVISION=d26bb61231c349cf6b7896fa83353113880e1ba3
VAE_LISTE=pruefsummen/vae.sha256
VAE_LISTE_SHA256=2ad9370544591205a224680527842065eecb0dbe4a2399a1034b89d025146233

REZEPT_DIGEST=sha256:0000000000000000000000000000000000000000000000000000000000000000
BAU_NAME="lab-qwen-image-21-offen-cu132:${VAE_REVISION:0:7}"
PORT=8195
LIZENZ_KENNUNG=qwen-research
LIZENZ_DATEI=lizenzen/LICENSE-QWEN-RESEARCH.txt
LIZENZ_SHA256=8dc973f024ff95966bea25866efa443fd16776dcb1001e681e3d467ea572b28d
LIZENZ_URL="https://huggingface.co/$VAE_REPO/blob/$VAE_REVISION/LICENSE"

# ---- Einstellungen ---------------------------------------------------------------------------------------------
PRECISION="${PRECISION:-bf16}"
TE_PRECISION="${TE_PRECISION:-bf16}"
COMPILE="${COMPILE:-1}"
WARMUP_SHAPES="${WARMUP_SHAPES:-1360x768}"
MINDEST_FREI_GIB="${MINDEST_FREI_GIB:-32}"
SPEICHER_GRENZE_GIB="${SPEICHER_GRENZE_GIB:-}"
WARTEN_S="${WARTEN_S:-300}"
DATEN_DIR="${DATEN_DIR:-$HOME/.local/share/nextgen-lab}"
ABBILD="${ABBILD:-}"
DRY=0; [[ "${DRY_RUN:-0}" == 1 ]] && DRY=1

NAME="lab-$KENNUNG"
NETZ="lab-$KENNUNG"
MODELL_DIR="$DATEN_DIR/modelle/$MODELL_REPO/$MODELL_REVISION"
TE_DIR="$DATEN_DIR/modelle/$TE_REPO/$TE_REVISION"
VAE_DIR="$DATEN_DIR/modelle/$VAE_REPO/$VAE_REVISION"
ARBEIT_DIR="$DATEN_DIR/arbeit/$KENNUNG"

log() { printf '[%s] %s\n' "$KENNUNG" "$*"; }
die() { printf '[%s] FEHLER: %s\n' "$KENNUNG" "$*" >&2; exit 1; }

# ---- Eingaben prüfen -------------------------------------------------------------------------------------------
[[ "$PRECISION" == bf16 || "$PRECISION" == fp8 || "$PRECISION" == fp8_sel || "$PRECISION" == nvfp4 || "$PRECISION" == nvfp4_sel ]] \
  || die "PRECISION ist bf16, fp8, fp8_sel, nvfp4 oder nvfp4_sel"
[[ "$TE_PRECISION" == bf16 || "$TE_PRECISION" == fp8 ]] || die "TE_PRECISION ist bf16 oder fp8"
[[ "$COMPILE" == 0 || "$COMPILE" == 1 ]] || die "COMPILE ist 0 oder 1"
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

  Das Modell Qwen-Image-2.1 steht unter dem Qwen Research License Agreement:
    Lizenztext    $LIZENZ_DATEI
    Modellkarte   $LIZENZ_URL
    Einschränkung Nur für Forschung/Evaluation (nicht-kommerziell ohne separate kommerzielle Lizenz).

  Wenn Sie die Lizenz annehmen, starten Sie erneut mit:
    LIZENZ_ANGENOMMEN=$LIZENZ_KENNUNG ./start.sh

EOF
  exit 3
}

abbild_bauen() {
  log "baue $BAU_NAME lokal aus server/"
  DOCKER_BUILDKIT=1 docker build -t "$BAU_NAME" -f bau/Dockerfile .
}

probe() {
  local antwort
  antwort=$(curl -sf --max-time 120 "http://$IP:$PORT/v1/images/generations" \
    -H 'Content-Type: application/json' \
    -d '{"prompt":"minimalist test card reading OK on cream paper","size":"1024x1024","steps":25,"cfg_scale":5.0,"seed":42}') \
    || die "Probe fehlgeschlagen: docker logs -f $NAME"
  [[ "$antwort" == *'"b64_json"'* ]] || die "Probe gab kein b64_json zurück"
  log "Probe-Bild (/v1/images/generations) erfolgreich generiert"
}

# ---- Befehl ----------------------------------------------------------------------------------------------------
UMGEBUNG=(
  -e HOME=/work
  -e XDG_CACHE_HOME=/work/.cache
  -e TORCHINDUCTOR_CACHE_DIR=/work/.inductor_cache
  -e DIT_DIR=/models/m/qwen-image-2.1-step90000-BF16
  -e TE_DIR=/models/te
  -e VAE_PATH=/models/vae/vae/diffusion_pytorch_model.safetensors
  -e OUTPUT_DIR=/work/outputs
  -e INPUT_DIR=/work/inputs
  -e MODEL_NAME=qwen-image-2.1-uncensored
  -e SERVER_HOST=0.0.0.0
  -e "SERVER_PORT=$PORT"
  -e "PRECISION=$PRECISION"
  -e "TE_PRECISION=$TE_PRECISION"
  -e "COMPILE=$COMPILE"
  -e "WARMUP_SHAPES=$WARMUP_SHAPES"
  -e HF_HUB_OFFLINE=1
  -e DO_NOT_TRACK=1
)
GRENZE=(); [[ -n "$SPEICHER_GRENZE_GIB" ]] && GRENZE=(--memory "${SPEICHER_GRENZE_GIB}g" --memory-swap "${SPEICHER_GRENZE_GIB}g")

docker_befehl() {
  printf '%s\0' docker run -d --name "$NAME" \
    --network "$NETZ" --user "$NUTZER" --cap-drop ALL --security-opt no-new-privileges \
    --read-only --tmpfs /tmp:rw,size=4g --shm-size 2g --pids-limit 4096 \
    ${GRENZE[@]+"${GRENZE[@]}"} --gpus all "${UMGEBUNG[@]}" \
    -v "$MODELL_DIR:/models/m:ro" \
    -v "$TE_DIR:/models/te:ro" \
    -v "$VAE_DIR:/models/vae:ro" \
    -v "$ARBEIT_DIR:/work:rw" \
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
revision_laden "$TE_REPO" "$TE_REVISION" "$TE_LISTE" "$TE_LISTE_SHA256" "$TE_DIR"
revision_laden "$VAE_REPO" "$VAE_REVISION" "$VAE_LISTE" "$VAE_LISTE_SHA256" "$VAE_DIR"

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
mkdir -p "$ARBEIT_DIR"/{.cache,.inductor_cache,outputs,inputs}
mapfile -d '' befehl < <(docker_befehl "$START_ABBILD")
"${befehl[@]}" >/dev/null
IP=$(docker inspect -f "{{(index .NetworkSettings.Networks \"$NETZ\").IPAddress}}" "$NAME")

# ---- 5. Warten & Probe -----------------------------------------------------------------------------------------
log "warte auf $NAME ($IP:$PORT)"
beginn=$SECONDS
until curl -sf --max-time 5 "http://$IP:$PORT/system_stats" >/dev/null 2>&1; do
  laeuft || { docker logs --tail 40 "$NAME" >&2 || true; die "Der Container hat sich beendet"; }
  (( SECONDS - beginn < WARTEN_S )) || die "nach $WARTEN_S s nicht bereit; Protokoll: docker logs -f $NAME"
  sleep 2
done
log "bereit nach $((SECONDS - beginn)) s"
probe
cat <<EOF

  Qwen Image 2.1 Uncensored läuft ($PRECISION, te=$TE_PRECISION, compile=$COMPILE).
    ComfyUI API    http://$IP:$PORT/system_stats , /prompt , /history , /view
    OpenAI API     http://$IP:$PORT/v1/images/generations , /v1/images/edits , /health
    Netz           $NETZ (intern, nur von diesem Rechner aus erreichbar)
    Protokoll      docker logs -f $NAME
    Anhalten       ./stop.sh

EOF
