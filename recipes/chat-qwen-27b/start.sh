#!/usr/bin/env bash
# Startet Qwen3.8 27B (FP8) mit vLLM ohne LAI, mit denselben Startwerten wie das LAI-Rezept chat-qwen-27b.
#
#   ./start.sh            Modell laden und prüfen, Abbild per Digest holen, Engine starten, eine Probeanfrage
#   ./start.sh neu        erst anhalten, dann neu starten
#   ./stop.sh             anhalten
#   DRY_RUN=1 ./start.sh  nur den docker-Befehl zeigen; lädt und startet nichts
#
# Einstellungen über die Umgebung:
#   KONTEXT (32768), PARALLEL (16), SPITZE_GIB (44, daraus der GPU-Anteil wie in LAI), MINDEST_FREI_GIB (48),
#   SPEICHER_GRENZE_GIB (leer = keine cgroup-Grenze), DATEN_DIR (~/.local/share/nextgen-lab), WARTEN_S (1800),
#   HF_TOKEN (nur falls Hugging Face es verlangt; wird nie ausgegeben)
#
# Schutzrahmen: internes Docker-Netz ohne Weg nach außen, kein root im Container, --cap-drop ALL,
# no-new-privileges, Dateisystem schreibgeschützt bis auf /work und /tmp, Modell nur lesbar.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

# ---- Rezept (fest) ---------------------------------------------------------------------------------------------
KENNUNG=chat-qwen-27b
MODELL_REPO=Qwen/Qwen3.8-27B-FP8
MODELL_REVISION=c3a462cc3d38cf351f3b26cbd763469eeb74ef81
MODELL_LISTE=pruefsummen/modell.sha256
MODELL_LISTE_SHA256=672384adde9415939da5ed916b6d02e20352aab9158d58fb95cf273de6b82e9e
MODELL_NAME=Qwen/Qwen3.8-27B-FP8
ABBILD=vllm/vllm-openai@sha256:09532aaa219c2cb459dba6690d4aef3feafefff6299460fb3f0097ff5ddaf4d1
PORT=8000

# ---- Einstellungen ---------------------------------------------------------------------------------------------
KONTEXT="${KONTEXT:-32768}"
PARALLEL="${PARALLEL:-16}"
SPITZE_GIB="${SPITZE_GIB:-44}"
MINDEST_FREI_GIB="${MINDEST_FREI_GIB:-48}"
SPEICHER_GRENZE_GIB="${SPEICHER_GRENZE_GIB:-}"
WARTEN_S="${WARTEN_S:-1800}"
DATEN_DIR="${DATEN_DIR:-$HOME/.local/share/nextgen-lab}"
DRY=0; [[ "${DRY_RUN:-0}" == 1 ]] && DRY=1

NAME="lab-$KENNUNG"
NETZ="lab-$KENNUNG"
MODELL_DIR="$DATEN_DIR/modelle/$MODELL_REPO/$MODELL_REVISION"
ARBEIT_DIR="$DATEN_DIR/arbeit/$KENNUNG"

log() { printf '[%s] %s\n' "$KENNUNG" "$*"; }
die() { printf '[%s] FEHLER: %s\n' "$KENNUNG" "$*" >&2; exit 1; }

# ---- Eingaben prüfen -------------------------------------------------------------------------------------------
[[ "$KONTEXT" =~ ^[1-9][0-9]*$ && "$KONTEXT" -le 262144 ]] || die "KONTEXT ist eine Tokenzahl bis 262144, nicht $KONTEXT"
[[ "$PARALLEL" =~ ^[1-9][0-9]?$ ]] || die "PARALLEL ist 1 bis 99, nicht $PARALLEL"
[[ "$SPITZE_GIB" =~ ^[1-9][0-9]*$ ]] || die "SPITZE_GIB ist eine ganze Zahl"
[[ "$MINDEST_FREI_GIB" =~ ^[0-9]+$ ]] || die "MINDEST_FREI_GIB ist eine ganze Zahl"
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

# GPU-Anteil wie in LAI: (Spitze - 4 GiB Grundlast) / gesamter Speicher, begrenzt auf 0,05 bis 0,9.
gpu_anteil() {
  awk -v s="$SPITZE_GIB" '/^MemTotal:/ { a = (s - 4) * 1048576 / $2; if (a < 0.05) a = 0.05; if (a > 0.9) a = 0.9; printf "%.3f", a }' /proc/meminfo
}

# ---- Befehl ----------------------------------------------------------------------------------------------------
ARGS=(/models/m --served-model-name "$MODELL_NAME" --host 0.0.0.0 --port "$PORT"
      --gpu-memory-utilization "$( (( DRY )) && echo '<anteil>' || gpu_anteil)"
      --max-model-len "$KONTEXT" --max-num-seqs "$PARALLEL")
UMGEBUNG=(-e USER=lai -e LOGNAME=lai -e VLLM_NO_USAGE_STATS=1 -e HOME=/work
          -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e DO_NOT_TRACK=1)
GRENZE=(); [[ -n "$SPEICHER_GRENZE_GIB" ]] && GRENZE=(--memory "${SPEICHER_GRENZE_GIB}g" --memory-swap "${SPEICHER_GRENZE_GIB}g")
docker_befehl() {
  printf '%s\0' docker run -d --name "$NAME" \
    --network "$NETZ" --user "$NUTZER" --cap-drop ALL --security-opt no-new-privileges \
    --read-only --tmpfs /tmp:rw,size=512m --shm-size 2g --pids-limit 4096 \
    ${GRENZE[@]+"${GRENZE[@]}"} --gpus all "${UMGEBUNG[@]}" -v "$MODELL_DIR:/models/m:ro" -v "$ARBEIT_DIR:/work:rw" \
    "$ABBILD" "${ARGS[@]}"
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

# ---- 2. Modell -------------------------------------------------------------------------------------------------
revision_laden "$MODELL_REPO" "$MODELL_REVISION" "$MODELL_LISTE" "$MODELL_LISTE_SHA256" "$MODELL_DIR"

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
mkdir -p "$ARBEIT_DIR"
mapfile -d '' befehl < <(docker_befehl)
"${befehl[@]}" >/dev/null
IP=$(docker inspect -f "{{(index .NetworkSettings.Networks \"$NETZ\").IPAddress}}" "$NAME")
URL="http://$IP:$PORT"

# ---- 5. Warten und Probe ---------------------------------------------------------------------------------------
log "lade das Modell (vLLM braucht beim ersten Start mehrere Minuten)"
beginn=$SECONDS
until curl -sf --max-time 5 "$URL/health" >/dev/null 2>&1; do
  laeuft || { docker logs --tail 40 "$NAME" >&2 || true; die "Die Engine hat sich beendet"; }
  (( SECONDS - beginn < WARTEN_S )) || die "nach $WARTEN_S s nicht bereit; sie läuft weiter: docker logs -f $NAME"
  sleep 3
done
log "bereit nach $((SECONDS - beginn)) s"
antwort=$(curl -s --max-time 300 "$URL/v1/chat/completions" -H 'Content-Type: application/json' \
  -d "{\"model\": \"$MODELL_NAME\", \"max_tokens\": 512, \"messages\": [{\"role\": \"user\", \"content\": \"Antworte mit OK.\"}]}" || true)
[[ "$antwort" == *'"choices"'* ]] || die "Probeanfrage ohne Antwort; die Engine läuft weiter: docker logs -f $NAME"
cat <<EOF

  $MODELL_NAME läuft.
    Schnittstelle  $URL/v1   (OpenAI-kompatibel, Modell: $MODELL_NAME)
    Netz           $NETZ (intern, nur von diesem Rechner aus erreichbar)
    Protokoll      docker logs -f $NAME
    Anhalten       ./stop.sh

EOF
