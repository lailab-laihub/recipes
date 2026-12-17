#!/usr/bin/env bash
# Startet Bilderzeugung mit ComfyUI und FLUX.1 schnell ohne LAI.
# Ein Abbild von ComfyUI gibt es nicht; das Skript baut es einmalig auf dem Gerät (bau/BAUEN.md).
#
#   ./start.sh            Lizenz zeigen, Modell laden und prüfen, Abbild bauen (einmalig), Engine starten, Probebild
#   ./start.sh neu        erst anhalten, dann neu starten
#   ./stop.sh             anhalten
#   DRY_RUN=1 ./start.sh  nur den docker-Befehl zeigen; lädt, baut und startet nichts
#
# Einstellungen über die Umgebung:
#   LIZENZ_ANGENOMMEN (apache-2.0, sonst zeigt das Skript nur die Lizenz), HF_TOKEN (Pflicht: FLUX.1 schnell ist auf
#   Hugging Face erst nach Zustimmung zu den Zugangsbedingungen ladbar; wird nie ausgegeben), MINDEST_FREI_GIB (46),
#   SPEICHER_GRENZE_GIB (leer = keine cgroup-Grenze), DATEN_DIR (~/.local/share/nextgen-lab), WARTEN_S (900),
#   ABBILD (eigenes Abbild als repo@sha256:… oder Abbild-ID sha256:…, sonst wird gebaut)
#
# Schutzrahmen: internes Docker-Netz ohne Weg nach außen, kein root im Container, --cap-drop ALL,
# no-new-privileges, Dateisystem schreibgeschützt bis auf /work und /tmp, Modell nur lesbar.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

# ---- Rezept (fest) ---------------------------------------------------------------------------------------------
KENNUNG=bild-flux-schnell
MODELL_REPO=black-forest-labs/FLUX.1-schnell
MODELL_REVISION=169573f54945f633efbe126a40a5676b4228363c
MODELL_LISTE=pruefsummen/modell.sha256
MODELL_LISTE_SHA256=413cb583106d07f74bc6abbce1a5464e8ce83833979d217461bd8d8d94ad8b48
TEXT_REPO=comfyanonymous/flux_text_encoders
TEXT_REVISION=6af2a98e3f615bdfa612fbd85da93d1ed5f69ef5
TEXT_LISTE=pruefsummen/textkodierer.sha256
TEXT_LISTE_SHA256=682afb5cbda83db852f85ff7c38fb87d612cec168eaaf45dba1622877ebe802d
# Bauweg: ComfyUI v0.48.0 am festen Commit, Dockerfile und Paketliste aus bau/, Basis CUDA 13.0.3 per Digest.
COMFY_GIT=https://github.com/Comfy-Org/ComfyUI.git
COMFY_COMMIT=96489a738aa2b10cf8505d63348543d5d9e0595a
BASIS="nvidia/cuda@sha256:7c7413a56200486f71f181cad9310f6fd31b6bb21816ade15fc9c1e1e927a5c1"
# Platzhalter in rezept.json, bis der erste Bau im Messlauf seinen Digest festhält.
REZEPT_DIGEST=sha256:0000000000000000000000000000000000000000000000000000000000000000
BAU_NAME="lab-comfyui:${COMFY_COMMIT:0:7}-cu130"
PORT=8188
LIZENZ_KENNUNG=apache-2.0
LIZENZ_URL="https://huggingface.co/$MODELL_REPO"

# ---- Einstellungen ---------------------------------------------------------------------------------------------
MINDEST_FREI_GIB="${MINDEST_FREI_GIB:-46}"
SPEICHER_GRENZE_GIB="${SPEICHER_GRENZE_GIB:-}"
WARTEN_S="${WARTEN_S:-900}"
DATEN_DIR="${DATEN_DIR:-$HOME/.local/share/nextgen-lab}"
ABBILD="${ABBILD:-}"
DRY=0; [[ "${DRY_RUN:-0}" == 1 ]] && DRY=1

NAME="lab-$KENNUNG"
NETZ="lab-$KENNUNG"
MODELL_DIR="$DATEN_DIR/modelle/$MODELL_REPO/$MODELL_REVISION"
TEXT_DIR="$DATEN_DIR/modelle/$TEXT_REPO/$TEXT_REVISION"
ARBEIT_DIR="$DATEN_DIR/arbeit/$KENNUNG"
BAU_DIR="$DATEN_DIR/bau/comfyui-${COMFY_COMMIT:0:12}"

log() { printf '[%s] %s\n' "$KENNUNG" "$*"; }
die() { printf '[%s] FEHLER: %s\n' "$KENNUNG" "$*" >&2; exit 1; }

# ---- Eingaben prüfen -------------------------------------------------------------------------------------------
[[ "$MINDEST_FREI_GIB" =~ ^[0-9]+$ ]] || die "MINDEST_FREI_GIB ist eine ganze Zahl"
[[ "$WARTEN_S" =~ ^[1-9][0-9]*$ ]] || die "WARTEN_S ist eine ganze Zahl"
[[ -z "$SPEICHER_GRENZE_GIB" || "$SPEICHER_GRENZE_GIB" =~ ^[1-9][0-9]*$ ]] || die "SPEICHER_GRENZE_GIB ist leer oder eine ganze Zahl"
[[ -z "$ABBILD" || "$ABBILD" =~ ^[a-z0-9][a-z0-9._/:-]*@sha256:[0-9a-f]{64}$ || "$ABBILD" =~ ^sha256:[0-9a-f]{64}$ ]] \
  || die "ABBILD nur mit Digest: repo@sha256:… oder sha256:… (Abbild-ID)"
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
      "https://huggingface.co/$repo/resolve/$revision/$pfad" || die "$pfad ließ sich nicht laden (Zugang auf Hugging Face freigegeben? HF_TOKEN gesetzt?)"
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

# Zeigt die Lizenz und verlangt die Annahme. Das Skript wertet die Lizenz nicht; Sie lesen und entscheiden.
lizenz_annehmen() {
  [[ "${LIZENZ_ANGENOMMEN:-}" == "$LIZENZ_KENNUNG" ]] && return
  cat <<EOF

  Das Modell FLUX.1 schnell steht laut Modellkarte unter der Apache License 2.0.
    Modellkarte   $LIZENZ_URL
    Zugang        Hugging Face gibt die Dateien erst frei, wenn Sie auf der Modellkarte den Zugangsbedingungen
                  zustimmen; danach lädt das Skript mit Ihrem HF_TOKEN.
    Engine        ComfyUI steht unter der GPL-3.0 (https://github.com/Comfy-Org/ComfyUI/blob/$COMFY_COMMIT/LICENSE).
    Textkodierer  CLIP-L und T5-XXL aus $TEXT_REPO, laut Modellkarte Apache-2.0.

  Wenn Sie die Lizenz annehmen, starten Sie erneut mit:
    LIZENZ_ANGENOMMEN=$LIZENZ_KENNUNG HF_TOKEN=… ./start.sh

EOF
  exit 3
}

# Baut das Abbild aus dem festen Commit von ComfyUI mit Dockerfile und Paketliste aus bau/. Die Basis kommt per Digest.
abbild_bauen() {
  command -v git >/dev/null || die "git fehlt (für den Bau)"
  if [[ ! -d "$BAU_DIR/ComfyUI/.git" ]]; then
    log "hole ComfyUI am Commit ${COMFY_COMMIT:0:7}"
    rm -rf "$BAU_DIR.teil" && mkdir -p "$BAU_DIR.teil/ComfyUI"
    git -C "$BAU_DIR.teil/ComfyUI" init -q
    git -C "$BAU_DIR.teil/ComfyUI" fetch -q --depth 1 "$COMFY_GIT" "$COMFY_COMMIT"
    git -C "$BAU_DIR.teil/ComfyUI" -c advice.detachedHead=false checkout -q FETCH_HEAD
    rm -rf "$BAU_DIR" && mv "$BAU_DIR.teil" "$BAU_DIR"
  fi
  [[ "$(git -C "$BAU_DIR/ComfyUI" rev-parse HEAD)" == "$COMFY_COMMIT" ]] || die "$BAU_DIR/ComfyUI ist nicht am Commit $COMFY_COMMIT (Ordner löschen)"
  [[ -z "$(git -C "$BAU_DIR/ComfyUI" status --porcelain)" ]] || die "$BAU_DIR/ComfyUI wurde verändert (Ordner löschen)"
  cp bau/Dockerfile bau/anforderungen.txt "$BAU_DIR/"
  docker image inspect "$BASIS" >/dev/null 2>&1 || { log "hole Basis $BASIS"; docker pull "$BASIS"; }
  log "baue $BAU_NAME (einmalig, dauert lange)"
  DOCKER_BUILDKIT=1 docker build --pull=false --build-arg "BASIS=$BASIS" -t "$BAU_NAME" "$BAU_DIR"
}

# Schickt comfyui/workflow.json an /prompt und wartet, bis /history eine Ausgabedatei nennt.
probe() {
  local antwort id verlauf beginn=$SECONDS
  antwort=$(curl -sf --max-time 30 "$URL/prompt" -H 'Content-Type: application/json' --data-binary @comfyui/workflow.json) \
    || die "Probe: /prompt hat den Workflow abgelehnt; die Engine läuft weiter: docker logs -f $NAME"
  id=$(printf '%s' "$antwort" | grep -o '"prompt_id": *"[A-Za-z0-9-]*"' | grep -o '[A-Za-z0-9-]*"$' | tr -d '"')
  [[ -n "$id" ]] || die "Probe: keine prompt_id in der Antwort"
  until verlauf=$(curl -sf --max-time 10 "$URL/history/$id") && [[ "$verlauf" == *'"filename"'* ]]; do
    [[ "$verlauf" != *'"status_str": "error"'* ]] || die "Probe: ComfyUI meldet einen Fehler; docker logs -f $NAME"
    (( SECONDS - beginn < WARTEN_S )) || die "Probe: nach $WARTEN_S s kein Ergebnis; sie läuft weiter: docker logs -f $NAME"
    sleep 5
  done
  log "Probe fertig nach $((SECONDS - beginn)) s, Ergebnis unter $ARBEIT_DIR/output/lab/"
}

# ---- Befehl ----------------------------------------------------------------------------------------------------
UMGEBUNG=(-e HOME=/work -e XDG_CACHE_HOME=/work/.cache -e TMPDIR=/tmp -e HF_HUB_OFFLINE=1 -e DO_NOT_TRACK=1
          -e HF_HUB_DISABLE_TELEMETRY=1)
START_ARGS=(--listen 0.0.0.0 --port "$PORT" --disable-auto-launch --offline
            --input-directory /work/input --output-directory /work/output --temp-directory /work/temp
            --user-directory /work/user --extra-model-paths-config /config/modellpfade.yaml)
GRENZE=(); [[ -n "$SPEICHER_GRENZE_GIB" ]] && GRENZE=(--memory "${SPEICHER_GRENZE_GIB}g" --memory-swap "${SPEICHER_GRENZE_GIB}g")
docker_befehl() {
  printf '%s\0' docker run -d --name "$NAME" \
    --network "$NETZ" --user "$NUTZER" --cap-drop ALL --security-opt no-new-privileges \
    --read-only --tmpfs /tmp:rw,size=1g --shm-size 8g --pids-limit 4096 \
    ${GRENZE[@]+"${GRENZE[@]}"} --gpus all "${UMGEBUNG[@]}" -v "$MODELL_DIR:/models/m:ro" -v "$TEXT_DIR:/models/text:ro" \
    -v "$PWD/comfyui/modellpfade.yaml:/config/modellpfade.yaml:ro" -v "$ARBEIT_DIR:/work:rw" \
    "$1" "${START_ARGS[@]}"
}

if (( DRY )); then
  log "DRY_RUN: es wird nichts geladen, gebaut oder gestartet"
  mapfile -d '' befehl < <(docker_befehl "${ABBILD:-$BAU_NAME}")
  printf '%q ' "${befehl[@]}"; echo
  exit 0
fi

# ---- 1. Voraussetzungen und Lizenz -----------------------------------------------------------------------------
lizenz_annehmen
[[ -n "${HF_TOKEN:-}" ]] || die "HF_TOKEN fehlt: FLUX.1 schnell lädt Hugging Face nur nach Zustimmung auf der Modellkarte"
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

# ---- 2. Modell und Textkodierer --------------------------------------------------------------------------------
revision_laden "$MODELL_REPO" "$MODELL_REVISION" "$MODELL_LISTE" "$MODELL_LISTE_SHA256" "$MODELL_DIR"
revision_laden "$TEXT_REPO" "$TEXT_REVISION" "$TEXT_LISTE" "$TEXT_LISTE_SHA256" "$TEXT_DIR"

# ---- 3. Abbild: eigenes per Digest oder auf dem Gerät gebaut ---------------------------------------------------
if [[ -n "$ABBILD" ]]; then
  docker image inspect "$ABBILD" >/dev/null 2>&1 || docker pull "$ABBILD"
  START_ABBILD="$ABBILD"
else
  docker image inspect "$BAU_NAME" >/dev/null 2>&1 || abbild_bauen
  START_ABBILD=$(docker image inspect -f '{{.Id}}' "$BAU_NAME")
  [[ "$START_ABBILD" == "$REZEPT_DIGEST" ]] || log "Abbild-ID $START_ABBILD (rezept.json nennt noch den Platzhalter; der Messlauf trägt den Digest ein)"
fi

# ---- 4. Speicher, Netz, Start ----------------------------------------------------------------------------------
frei=$(awk '/^MemAvailable:/ { print int($2 / 1048576) }' /proc/meminfo)
if (( frei < MINDEST_FREI_GIB )); then
  [[ "${SPEICHER_PRUEFEN:-1}" == 0 ]] || die "nur $frei GiB frei, gebraucht rund $MINDEST_FREI_GIB GiB (SPEICHER_PRUEFEN=0 startet trotzdem)"
  log "Warnung: nur $frei GiB frei"
fi
docker network inspect "$NETZ" >/dev/null 2>&1 || docker network create --internal "$NETZ" >/dev/null
docker rm -f "$NAME" >/dev/null 2>&1 || true
mkdir -p "$ARBEIT_DIR"/{input,output,temp,user,.cache}
mapfile -d '' befehl < <(docker_befehl "$START_ABBILD")
"${befehl[@]}" >/dev/null
IP=$(docker inspect -f "{{(index .NetworkSettings.Networks \"$NETZ\").IPAddress}}" "$NAME")
URL="http://$IP:$PORT"

# ---- 5. Warten und Probe ---------------------------------------------------------------------------------------
log "warte auf ComfyUI"
beginn=$SECONDS
until curl -sf --max-time 5 "$URL/system_stats" >/dev/null 2>&1; do
  laeuft || { docker logs --tail 40 "$NAME" >&2 || true; die "Die Engine hat sich beendet"; }
  (( SECONDS - beginn < WARTEN_S )) || die "nach $WARTEN_S s nicht bereit; sie läuft weiter: docker logs -f $NAME"
  sleep 3
done
log "bereit nach $((SECONDS - beginn)) s; Probebild (lädt beim ersten Mal das Modell)"
probe
cat <<EOF

  ComfyUI mit $MODELL_REPO läuft.
    Schnittstelle  $URL/prompt   (ComfyUI-API: /prompt, /history/<id>, /view, /system_stats)
    Workflow       comfyui/workflow.json (Beispiel), comfyui/lai-adapter-optionen.json (für LAI)
    Ergebnisse     $ARBEIT_DIR/output
    Netz           $NETZ (intern, nur von diesem Rechner aus erreichbar)
    Protokoll      docker logs -f $NAME
    Anhalten       ./stop.sh

EOF
