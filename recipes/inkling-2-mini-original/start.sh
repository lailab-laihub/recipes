#!/usr/bin/env bash
# Startet Inkling 2 Mini (Original von Thinking Machines) auf TensorFold ohne LAI. Engine und Einstellungen sind
# dieselben wie beim gemessenen Rezept chat-inkling-2-mini (Messlauf vom 03.12.2026); diese Variante ist noch nicht gemessen.
#
#   ./start.sh            Modell laden und prüfen, Abbild bauen (einmalig), Engine starten, eine Probeanfrage
#   ./start.sh neu        erst anhalten, dann neu starten
#   ./stop.sh             anhalten
#   DRY_RUN=1 ./start.sh  nur den docker-Befehl zeigen; lädt, baut und startet nichts
#
# Einstellungen über die Umgebung:
#   KONTEXT (32768), PARALLEL (2), MAX_TOKENS (8192), DENKEN (1), DRAFTER (1), BILD (1), KV_CACHE (fp8),
#   SPEICHER_RESERVE_GIB (9), MINDEST_FREI_GIB (40), SPEICHER_GRENZE_GIB (leer = keine cgroup-Grenze),
#   DATEN_DIR (~/.local/share/nextgen-lab), ABBILD (eigenes Abbild als repo@sha256:…, sonst wird gebaut),
#   WARTEN_S (1800), HF_TOKEN (nur falls Hugging Face es verlangt; wird nie ausgegeben)
#
# Schutzrahmen: internes Docker-Netz ohne Weg nach außen, kein root im Container, --cap-drop ALL,
# no-new-privileges, Dateisystem schreibgeschützt bis auf /work und /tmp, Modell und Drafter nur lesbar.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

# ---- Rezept (fest) -------------------------------------------------------------------------------------------------
KENNUNG=chat-inkling-2-mini-original
MODELL_REPO=thinkingmachines/Inkling-2-Mini
MODELL_REVISION=7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6
MODELL_LISTE=pruefsummen/modell.sha256
MODELL_LISTE_SHA256=af280d7391953255cb7b09f845c58dc615c8446b548f2bbb895fc3591bbac57c
MODELL_NAME=Inkling-2-Mini
MIA_RERISKED=0
DRAFTER_REPO=incoai/Inkling-2-Mini-DFlash2
DRAFTER_REVISION=4f9088ea66c21f2b99ed657d1941c306b03e84d2
DRAFTER_LISTE=pruefsummen/drafter.sha256
DRAFTER_LISTE_SHA256=e906253c5a1098656dbbcb3beb97a202b2144c986a4d83434494ec1d2bea7ed2
# Bauweg des Abbilds: Rezept von MiaAI-Lab (Apache-2.0) mit TensorFold dc2ca8a und den Patches 0001 bis 0050.
MIA_REPO=https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold.git
MIA_COMMIT=3c1c460cc9e0d1aeee97060f99c76ea45c8de92d
PATCHES_HASH=1cc8894236e5
BASIS_ABBILD=nvcr.io/nvidia/pytorch:26.07-py3
BASIS_DIGEST=sha256:2140e699b3beaf7f96a0081fd9c9406bc3832b435cdb60dfa2d261f7d2f34a1c
GEMESSEN_DIGEST=sha256:3e4a283c88ae97df0146eef2cc71decf862a8c37961a2202d029712215ac67af
PORT=8000

# ---- Einstellungen (wie im Messlauf der Variante Derisked) ---------------------------------------------------------
KONTEXT="${KONTEXT:-32768}"
PARALLEL="${PARALLEL:-2}"
MAX_TOKENS="${MAX_TOKENS:-8192}"
DENKEN="${DENKEN:-1}"
DRAFTER="${DRAFTER:-1}"
BILD="${BILD:-1}"
KV_CACHE="${KV_CACHE:-fp8}"
SPEICHER_RESERVE_GIB="${SPEICHER_RESERVE_GIB:-9}"
MINDEST_FREI_GIB="${MINDEST_FREI_GIB:-40}"
SPEICHER_GRENZE_GIB="${SPEICHER_GRENZE_GIB:-}"
WARTEN_S="${WARTEN_S:-1800}"
DATEN_DIR="${DATEN_DIR:-$HOME/.local/share/nextgen-lab}"
ABBILD="${ABBILD:-}"
DRY=0; [[ "${DRY_RUN:-0}" == 1 ]] && DRY=1

NAME="lab-$KENNUNG"
NETZ="lab-$KENNUNG"
MODELL_DIR="$DATEN_DIR/modelle/$MODELL_REPO/$MODELL_REVISION"
DRAFTER_DIR="$DATEN_DIR/modelle/$DRAFTER_REPO/$DRAFTER_REVISION"
ARBEIT_DIR="$DATEN_DIR/arbeit/$KENNUNG"
BAU_DIR="$DATEN_DIR/bau/mia-${MIA_COMMIT:0:7}"

log() { printf '[%s] %s\n' "$KENNUNG" "$*"; }
die() { printf '[%s] FEHLER: %s\n' "$KENNUNG" "$*" >&2; exit 1; }

# ---- Eingaben prüfen -----------------------------------------------------------------------------------------------
[[ "$KONTEXT" =~ ^[1-9][0-9]*$ && "$KONTEXT" -le 1048576 ]] || die "KONTEXT ist eine Tokenzahl bis 1048576, nicht $KONTEXT"
[[ "$PARALLEL" =~ ^([1-9]|1[0-6])$ ]] || die "PARALLEL ist 1 bis 16, nicht $PARALLEL"
[[ "$MAX_TOKENS" =~ ^[1-9][0-9]*$ ]] || die "MAX_TOKENS ist eine Tokenzahl, nicht $MAX_TOKENS"
for v in DENKEN DRAFTER BILD; do [[ "${!v}" =~ ^[01]$ ]] || die "$v ist 0 oder 1, nicht ${!v}"; done
[[ "$KV_CACHE" =~ ^(fp8|bf16)$ ]] || die "KV_CACHE ist fp8 oder bf16, nicht $KV_CACHE"
[[ "$SPEICHER_RESERVE_GIB" =~ ^[0-9]+$ ]] || die "SPEICHER_RESERVE_GIB ist eine ganze Zahl"
[[ "$MINDEST_FREI_GIB" =~ ^[0-9]+$ ]] || die "MINDEST_FREI_GIB ist eine ganze Zahl"
[[ -z "$SPEICHER_GRENZE_GIB" || "$SPEICHER_GRENZE_GIB" =~ ^[1-9][0-9]*$ ]] || die "SPEICHER_GRENZE_GIB ist leer oder eine ganze Zahl"
[[ -z "$ABBILD" || "$ABBILD" =~ ^[a-z0-9][a-z0-9._/:-]*@sha256:[0-9a-f]{64}$ ]] || die "ABBILD nur mit Digest: repo@sha256:…"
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

# ---- Hilfen --------------------------------------------------------------------------------------------------------
laeuft() { [[ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" == true ]]; }

# Lädt jede Datei der Liste aus der festen Revision und prüft danach alle SHA-256-Summen.
# Die Liste selbst ist mit ihrem Hash festgehalten (derselbe Wert steht in rezept.json unter quellen[].sha256).
revision_laden() {
  local repo=$1 revision=$2 liste="$PWD/$3" liste_sha=$4 ziel=$5 pfad stempel
  [[ "$(sha256sum "$liste" | cut -d' ' -f1)" == "$liste_sha" ]] || die "$3 wurde verändert (Hash passt nicht zum Rezept)"
  mkdir -p "$ziel"
  local -a auth=(); [[ -n "${HF_TOKEN:-}" ]] && auth=(-H "Authorization: Bearer $HF_TOKEN")
  while read -r _ pfad; do
    [[ "$pfad" != /* && "$pfad" != *..* ]] || die "unzulässiger Pfad in $liste: $pfad"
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

# Baut das Abbild mit Mias scripts/prepare.sh aus dem festen Commit. Die Basis wird per Digest geholt.
abbild_bauen() {
  command -v git >/dev/null || die "git fehlt"
  if [[ ! -d "$BAU_DIR/.git" ]]; then
    log "hole das Rezept von MiaAI-Lab (Commit ${MIA_COMMIT:0:7})"
    git clone -q "$MIA_REPO" "$BAU_DIR"
  fi
  git -C "$BAU_DIR" -c advice.detachedHead=false checkout -q "$MIA_COMMIT" || die "Commit $MIA_COMMIT fehlt im Rezept von MiaAI-Lab"
  [[ "$(git -C "$BAU_DIR" rev-parse HEAD)" == "$MIA_COMMIT" ]] || die "falscher Commit in $BAU_DIR"
  [[ -z "$(git -C "$BAU_DIR" status --porcelain)" ]] || die "$BAU_DIR hat lokale Änderungen"
  local hash
  hash=$(cd "$BAU_DIR" && bash -c 'source scripts/config.sh >/dev/null && image_hash')
  [[ "$hash" == "$PATCHES_HASH" ]] || die "Patches-Hash $hash statt $PATCHES_HASH"
  if ! docker image inspect "$BASIS_ABBILD" >/dev/null 2>&1 ||
     [[ "$(docker image inspect -f '{{join .RepoDigests " "}}' "$BASIS_ABBILD")" != *"$BASIS_DIGEST"* ]]; then
    log "hole die Basis ${BASIS_ABBILD%%:*}@${BASIS_DIGEST:0:19}…"
    docker pull "${BASIS_ABBILD%%:*}@$BASIS_DIGEST"
    docker tag "${BASIS_ABBILD%%:*}@$BASIS_DIGEST" "$BASIS_ABBILD"
  fi
  log "baue das Abbild (beim ersten Mal rund eine Stunde)"
  (cd "$BAU_DIR" && RERISKED=$MIA_RERISKED MODEL_DIR="$MODELL_DIR" MODEL_FETCH=0 DRAFTER_DIR="$DRAFTER_DIR" DRAFTER_FETCH=0 \
     DRAFTS=$DRAFTER DRAFTER=dflash2 STATE_DIR="$DATEN_DIR/bau/zustand" KERNEL_CACHE="$DATEN_DIR/bau/cache" ./scripts/prepare.sh)
}

abbild_waehlen() {
  if [[ -n "$ABBILD" ]]; then
    docker image inspect "$ABBILD" >/dev/null 2>&1 || docker pull "$ABBILD"
    BILD_ID=$(docker image inspect -f '{{.Id}}' "$ABBILD")
    [[ "$ABBILD" == *"@$GEMESSEN_DIGEST" ]] || log "Hinweis: $ABBILD ist nicht das gemessene Abbild (${GEMESSEN_DIGEST:0:19}…)"
  else
    local tag="tensorfold-inkling2:c4-dc2ca8a"
    if [[ "$(docker image inspect -f '{{index .Config.Labels "tf.patches"}}' "$tag" 2>/dev/null)" != "$PATCHES_HASH" ]]; then
      abbild_bauen
    fi
    BILD_ID=$(docker image inspect -f '{{.Id}}' "$tag")
  fi
  [[ "$(docker image inspect -f '{{index .Config.Labels "tf.patches"}}' "$BILD_ID")" == "$PATCHES_HASH" ]] ||
    die "Das Abbild trägt nicht die Patches $PATCHES_HASH"
}

# ---- Befehl --------------------------------------------------------------------------------------------------------
ARGS=(serve /models/m --name "$MODELL_NAME" --host 0.0.0.0 --port "$PORT"
      --context "$KONTEXT" --parallel "$PARALLEL" --max-tokens "$MAX_TOKENS")
if [[ "$DENKEN" == 1 ]]; then ARGS+=(--thinking); else ARGS+=(--no-thinking); fi
MOUNTS=(-v "$MODELL_DIR:/models/m:ro")
if [[ "$DRAFTER" == 1 ]]; then ARGS+=(--drafter /models/drafter); MOUNTS+=(-v "$DRAFTER_DIR:/models/drafter:ro")
else ARGS+=(--no-drafts); fi
[[ "$BILD" == 1 ]] && ARGS+=(--vision)
ARGS+=(--kv-cache "$KV_CACHE")
UMGEBUNG=(-e TF_INKLING2_ATTN_FP8_TC=1 -e TF_INKLING2_ATTN_FP8=1 -e TF_INKLING2_PREFILL_TC=1 -e TF_REASONING_FIELD=both
          -e "TENSORFOLD_MEMORY_RESERVE_GIB=$SPEICHER_RESERVE_GIB" -e CUDA_CACHE_PATH=/work/nv -e HOME=/work
          -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e DO_NOT_TRACK=1)
GRENZE=(); [[ -n "$SPEICHER_GRENZE_GIB" ]] && GRENZE=(--memory "${SPEICHER_GRENZE_GIB}g" --memory-swap "${SPEICHER_GRENZE_GIB}g")
docker_befehl() {
  printf '%s\0' docker run -d --name "$NAME" \
    --network "$NETZ" --user "$NUTZER" --cap-drop ALL --security-opt no-new-privileges \
    --read-only --tmpfs /tmp:rw,size=512m --shm-size 2g --ulimit memlock=-1 --ulimit stack=67108864 --pids-limit 4096 \
    ${GRENZE[@]+"${GRENZE[@]}"} --gpus all "${UMGEBUNG[@]}" "${MOUNTS[@]}" -v "$ARBEIT_DIR:/work:rw" \
    --entrypoint /opt/tensorfold/native/bin/tensorfold-native "$1" "${ARGS[@]}"
}

if (( DRY )); then
  log "DRY_RUN: es wird nichts geladen, gebaut oder gestartet"
  mapfile -d '' befehl < <(docker_befehl "${ABBILD:-tensorfold-inkling2:c4-dc2ca8a}")
  printf '%q ' "${befehl[@]}"; echo
  exit 0
fi

# ---- 1. Voraussetzungen --------------------------------------------------------------------------------------------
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

# ---- 2. Modell und Drafter -----------------------------------------------------------------------------------------
revision_laden "$MODELL_REPO" "$MODELL_REVISION" "$MODELL_LISTE" "$MODELL_LISTE_SHA256" "$MODELL_DIR"
[[ "$DRAFTER" == 1 ]] && revision_laden "$DRAFTER_REPO" "$DRAFTER_REVISION" "$DRAFTER_LISTE" "$DRAFTER_LISTE_SHA256" "$DRAFTER_DIR"

# ---- 3. Abbild -----------------------------------------------------------------------------------------------------
abbild_waehlen
log "Abbild $BILD_ID"

# ---- 4. Speicher, Netz, Start --------------------------------------------------------------------------------------
frei=$(awk '/^MemAvailable:/ { print int($2 / 1048576) }' /proc/meminfo)
if (( frei < MINDEST_FREI_GIB )); then
  [[ "${SPEICHER_PRUEFEN:-1}" == 0 ]] || die "nur $frei GiB frei, gebraucht rund $MINDEST_FREI_GIB GiB (SPEICHER_PRUEFEN=0 startet trotzdem)"
  log "Warnung: nur $frei GiB frei"
fi
docker network inspect "$NETZ" >/dev/null 2>&1 || docker network create --internal "$NETZ" >/dev/null
docker rm -f "$NAME" >/dev/null 2>&1 || true
mkdir -p "$ARBEIT_DIR/nv"
mapfile -d '' befehl < <(docker_befehl "$BILD_ID")
"${befehl[@]}" >/dev/null
IP=$(docker inspect -f "{{(index .NetworkSettings.Networks \"$NETZ\").IPAddress}}" "$NAME")
URL="http://$IP:$PORT"

# ---- 5. Warten und Probe -------------------------------------------------------------------------------------------
log "lade das Modell (beim ersten Start mit leerem Kernel-Cache länger)"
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
