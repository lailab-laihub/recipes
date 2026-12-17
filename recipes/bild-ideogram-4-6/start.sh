#!/usr/bin/env bash
# Startet Ideogram 4.6 dev (Text-to-Image & Image-Edit) für DGX Spark (sm_121) über den optimierten OpenAI-Server.
# Bietet /v1/images/generations, /v1/images/edits, /health und /v1/models.
#
#   ./start.sh            Lizenz prüfen, Modell laden & prüfen, Abbild bauen (einmalig), Server starten & testen
#   ./start.sh neu        erst anhalten, dann neu starten
#   ./stop.sh             anhalten
#   DRY_RUN=1 ./start.sh  nur den docker-Befehl zeigen; lädt, baut und startet nichts
#
# Einstellungen über die Umgebung:
#   LIZENZ_ANGENOMMEN (ideogram-4-6-nc, sonst zeigt das Skript die Modelllizenz)
#   HF_TOKEN (Pflicht für erstmaligen Download des gated Modell-Repos auf Hugging Face)
#   PRECISION (fp8 = Standard ~25 GiB CUDA & ~12,3 s T2I; nvfp4 = Blackwell FP4 ~25,6 GiB & ~10,2 s T2I; bf16 = verlustfrei ~39 GiB & ~16,7 s)
#   COMPILE (1 = torch.compile mit dynamic=True & Cache, 0 = ohne Compile)
#   MAGIC_PROMPT_DEFAULT (0 = direkte Prompt-Strukturierung ohne 8B-LLM-Wartezeit, 1 = aktiv)
#   MAGIC_PROMPT_URL (optional, z. B. http://127.0.0.1:8106/v1 für schnellen vLLM-FP8-Sidecar)
#   MAGIC_PROMPT_MODEL (magic-prompt-llm), MAGIC_PROMPT_API_KEY (leer)
#   MINDEST_FREI_GIB (32), SPEICHER_GRENZE_GIB (leer = keine cgroup-Grenze), WARTEN_S (600)
#   DATEN_DIR (~/.local/share/nextgen-lab), ABBILD (eigenes repo@sha256:… oder sha256:…)
#
# Schutzrahmen: internes Docker-Netz ohne Weg nach außen, kein root im Container, --cap-drop ALL,
# no-new-privileges, Dateisystem schreibgeschützt bis auf /work und /tmp, Modell nur lesbar.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

# ---- Rezept (fest) ---------------------------------------------------------------------------------------------
KENNUNG=bild-ideogram-4-6
MODELL_REPO=ideogram-ai/Ideogram-4.6-dev
MODELL_REVISION=3293483fef40536b15b2edbb9696ecb870432493
MODELL_LISTE=pruefsummen/modell.sha256
MODELL_LISTE_SHA256=e8484cab90bc0cdc7ca062c1bc34ef9e2138a9885fdfaf68283cc69fe377da0b
IDEOGRAM_REPO=https://github.com/ideogram-oss/ideogram4.6.git
IDEOGRAM_COMMIT=8d4685de27e2ba222dee8c757842c923f4cbb67d
REZEPT_DIGEST=sha256:0000000000000000000000000000000000000000000000000000000000000000
BAU_NAME="lab-ideogram-4-6-cu130:${IDEOGRAM_COMMIT:0:7}"
PORT=8000
LIZENZ_KENNUNG=ideogram-4-6-nc
LIZENZ_DATEI=lizenzen/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL.txt
LIZENZ_SHA256=e964eeed3f8830082eb447afb4353a17969d3463da6c6cb8fad8737551957597
LIZENZ_URL="https://huggingface.co/$MODELL_REPO/blob/$MODELL_REVISION/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL"

# ---- Einstellungen ---------------------------------------------------------------------------------------------
PRECISION="${PRECISION:-fp8}"
COMPILE="${COMPILE:-1}"
MAGIC_PROMPT_DEFAULT="${MAGIC_PROMPT_DEFAULT:-0}"
MAGIC_PROMPT_URL="${MAGIC_PROMPT_URL:-}"
MAGIC_PROMPT_MODEL="${MAGIC_PROMPT_MODEL:-magic-prompt-llm}"
MAGIC_PROMPT_API_KEY="${MAGIC_PROMPT_API_KEY:-}"
WARMUP_SHAPES="${WARMUP_SHAPES:-1024x1024}"
MINDEST_FREI_GIB="${MINDEST_FREI_GIB:-32}"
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
[[ "$PRECISION" == fp8 || "$PRECISION" == nvfp4 || "$PRECISION" == nvfp4-mlp || "$PRECISION" == bf16 ]] \
  || die "PRECISION ist fp8, nvfp4, nvfp4-mlp oder bf16"
[[ "$COMPILE" == 0 || "$COMPILE" == 1 ]] || die "COMPILE ist 0 oder 1"
[[ "$MAGIC_PROMPT_DEFAULT" == 0 || "$MAGIC_PROMPT_DEFAULT" == 1 ]] || die "MAGIC_PROMPT_DEFAULT ist 0 oder 1"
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
      "https://huggingface.co/$repo/resolve/$revision/$pfad" || die "$pfad ließ sich nicht laden (Lizenz auf Hugging Face akzeptiert und HF_TOKEN gesetzt?)"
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

  Das Modell $MODELL_REPO steht unter der Ideogram 4.6 Non-Commercial License Agreement:
    Lizenztext    $LIZENZ_DATEI
    Modellkarte   $LIZENZ_URL
    Einschränkung Nicht-kommerziell bzw. kommerziell nur bis 1 Mio. USD Jahresumsatz; kein Hosting-/API-Weiterverkauf ohne Vertrag.

  Wenn Sie die Lizenz annehmen, starten Sie erneut mit:
    LIZENZ_ANGENOMMEN=$LIZENZ_KENNUNG HF_TOKEN=… ./start.sh

EOF
  exit 3
}

abbild_bauen() {
  log "baue $BAU_NAME lokal aus $IDEOGRAM_REPO@${IDEOGRAM_COMMIT:0:7}"
  DOCKER_BUILDKIT=1 docker build \
    --build-arg "IDEOGRAM_REPO=$IDEOGRAM_REPO" \
    --build-arg "IDEOGRAM_REF=$IDEOGRAM_COMMIT" \
    -t "$BAU_NAME" -f bau/Dockerfile .
}

probe() {
  local antwort
  antwort=$(curl -sf --max-time 120 "http://$IP:$PORT/v1/images/generations" \
    -H 'Content-Type: application/json' \
    -d '{"prompt":"minimalist test card reading OK on cream paper","size":"512x512","seed":42}') \
    || die "Probe fehlgeschlagen: docker logs -f $NAME"
  [[ "$antwort" == *'"b64_json"'* ]] || die "Probe gab kein b64_json zurück"
  log "Probe-Bild (/v1/images/generations) erfolgreich generiert"
}

# ---- Befehl ----------------------------------------------------------------------------------------------------
UMGEBUNG=(
  -e HOME=/work
  -e XDG_CACHE_HOME=/work/.cache
  -e TORCHINDUCTOR_CACHE_DIR=/work/.inductor_cache
  -e MODEL_DIR=/models/m
  -e MODEL_NAME=ideogram-4.6-dev
  -e SERVER_HOST=0.0.0.0
  -e "SERVER_PORT=$PORT"
  -e "PRECISION=$PRECISION"
  -e "COMPILE=$COMPILE"
  -e "MAGIC_PROMPT_DEFAULT=$MAGIC_PROMPT_DEFAULT"
  -e "MAGIC_PROMPT_URL=$MAGIC_PROMPT_URL"
  -e "MAGIC_PROMPT_MODEL=$MAGIC_PROMPT_MODEL"
  -e "MAGIC_PROMPT_API_KEY=$MAGIC_PROMPT_API_KEY"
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

# ---- 2. Modell laden & prüfen ----------------------------------------------------------------------------------
revision_laden "$MODELL_REPO" "$MODELL_REVISION" "$MODELL_LISTE" "$MODELL_LISTE_SHA256" "$MODELL_DIR"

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
mkdir -p "$ARBEIT_DIR"/{.cache,.inductor_cache}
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

  Ideogram 4.6 dev läuft ($PRECISION, compile=$COMPILE).
    Generierung    http://$IP:$PORT/v1/images/generations
    Bearbeitung    http://$IP:$PORT/v1/images/edits
    Modelle/Health http://$IP:$PORT/v1/models , /health
    Netz           $NETZ (intern, nur von diesem Rechner aus erreichbar)
    Protokoll      docker logs -f $NAME
    Anhalten       ./stop.sh

EOF
