# FLUX.1 schnell auf ComfyUI

Bilder aus Text mit FLUX.1 schnell von Black Forest Labs (12 Mrd. Parameter), ausgeführt mit
[ComfyUI](https://github.com/Comfy-Org/ComfyUI). Das Modell ist auf wenige Schritte trainiert: 1 bis 4 Schritte
genügen, Vorgabe sind 4. Schnittstelle ist die API von ComfyUI: `POST /prompt` mit einem Workflow, dann
`GET /history/<prompt_id>` und `GET /view` für die Datei.

Ein Abbild von ComfyUI veröffentlicht Comfy Org nicht. `start.sh` baut es deshalb beim ersten Start auf dem Gerät,
aus einem festen Commit, mit CUDA 13.0 und mit Paketen per SHA-256. Die Schritte stehen in
[`bau/BAUEN.md`](bau/BAUEN.md). Das Rezept [`video-wan-2-1`](../video-wan-2-1/) nutzt denselben Bau.

## Lizenz

Das Modell steht laut Modellkarte unter der **Apache License 2.0**. Hugging Face gibt die Dateien aber erst frei, wenn
Sie auf der [Modellkarte](https://huggingface.co/black-forest-labs/FLUX.1-schnell) den Zugangsbedingungen zustimmen.
Danach lädt `start.sh` mit Ihrem `HF_TOKEN`. Das Skript zeigt die Lizenzen und startet erst mit
`LIZENZ_ANGENOMMEN=apache-2.0`. In LAI nimmt die Verwaltung sie vor dem Laden an.

## Voraussetzungen

- NVIDIA DGX Spark oder ein anderes Linux-Gerät mit NVIDIA-GPU (arm64), Treiber 580 oder neuer
- Docker mit NVIDIA Container Toolkit und BuildKit, Ihr Nutzer in der Gruppe `docker`
- `curl`, `sha256sum`, `flock`, `git`
- rund 46 GiB freier Speicher beim Start, rund 34 GB für die Modelldateien, Platz für den Bau des Abbilds
- beim ersten Start Internet: Hugging Face (Modell, mit Zugang), GitHub (ComfyUI), Docker Hub (Basis), PyPI und
  download.pytorch.org (Pakete beim Bau)

## Starten

```sh
LIZENZ_ANGENOMMEN=apache-2.0 HF_TOKEN=… ./start.sh   # lädt und prüft das Modell, baut das Abbild einmalig, startet
./start.sh neu                                       # anhalten und neu starten
./stop.sh                                            # anhalten; Modell, Abbild und Ergebnisse bleiben
DRY_RUN=1 ./start.sh                                 # nur den docker-Befehl zeigen
```

Am Ende nennt das Skript die Adresse, zum Beispiel `http://172.18.0.2:8188`:

```sh
curl http://172.18.0.2:8188/prompt -H 'Content-Type: application/json' --data-binary @comfyui/workflow.json
# Antwort: {"prompt_id": "…"}; dann /history/<prompt_id> abfragen, bis outputs."9".images die Datei nennt
```

Die Bilder liegen in `~/.local/share/nextgen-lab/arbeit/bild-flux-schnell/output/`.

Was `start.sh` tut:

1. Zeigt die Lizenzen und bricht ohne Annahme oder ohne `HF_TOKEN` ab.
2. Lädt die Dateien aus `black-forest-labs/FLUX.1-schnell@169573f` und `comfyanonymous/flux_text_encoders@6af2a98` und
   prüft sie gegen [`pruefsummen/`](pruefsummen/).
3. Baut das Abbild nach [`bau/BAUEN.md`](bau/BAUEN.md), falls es fehlt. Mit `ABBILD=repo@sha256:…` oder
   `ABBILD=sha256:…` nimmt es stattdessen ein vorhandenes.
4. Startet den Container im Schutzrahmen: internes Netz, eigener Nutzer statt root, `--cap-drop ALL`,
   `no-new-privileges`, Dateisystem schreibgeschützt bis auf `/work` und `/tmp`, Modelle nur lesbar. ComfyUI läuft
   mit `--offline` (keine Bezahl-Knoten) und findet die Modelle über [`comfyui/modellpfade.yaml`](comfyui/modellpfade.yaml).
5. Wartet auf `/system_stats` und erzeugt ein Probebild mit [`comfyui/workflow.json`](comfyui/workflow.json).

## Workflows

| Datei | Zweck |
|---|---|
| [`comfyui/workflow.json`](comfyui/workflow.json) | Beispiel im API-Format, direkt für `POST /prompt`: 1024 × 1024, 4 Schritte, `euler`, CFG 1 |
| [`comfyui/lai-adapter-optionen.json`](comfyui/lai-adapter-optionen.json) | derselbe Graph mit Platzhaltern (`{prompt}`, `{width}`, `{height}`, `{seed}`, `{steps}`) für LAI, Bauart `arbeitsablauf`; 5 Formate, 1 bis 8 Schritte |

Den negativen Text nutzt FLUX.1 schnell bei CFG 1 nicht; der Graph setzt dafür `ConditioningZeroOut`.

## Einstellungen

| Variable | Vorgabe | Bedeutung |
|---|---|---|
| `HF_TOKEN` | leer | Pflicht; Token Ihres Kontos bei Hugging Face mit Zugang zum Modell, wird nie ausgegeben |
| `MINDEST_FREI_GIB` | 46 | Start nur, wenn so viel Speicher frei ist (`SPEICHER_PRUEFEN=0` startet trotzdem) |
| `SPEICHER_GRENZE_GIB` | leer | Obergrenze des Containers |
| `WARTEN_S` | 900 | so lange wartet das Skript auf `/system_stats` und auf das Probebild |
| `ABBILD` | leer | eigenes Abbild statt Bau |
| `DATEN_DIR` | `~/.local/share/nextgen-lab` | Modelle, Bau und Arbeitsordner |

## Messwerte

Noch nicht gemessen und noch nicht gebaut. 34 GiB in Ruhe und 40 GiB Spitze sind eine Schätzung aus der Größe der
Dateien. Gemessen werden Ladezeit, Speicher und Sekunden je Bild; Token gibt es bei Bildern nicht. Siehe
[`messwerte.json`](messwerte.json).

## Lizenzen

| Bestandteil | Lizenz |
|---|---|
| Modell FLUX.1 schnell | Apache-2.0 laut [Modellkarte](https://huggingface.co/black-forest-labs/FLUX.1-schnell); Zugang nach Zustimmung auf Hugging Face, Annahme nötig |
| Textkodierer CLIP-L und T5-XXL | Apache-2.0 laut [Modellkarte](https://huggingface.co/comfyanonymous/flux_text_encoders) |
| ComfyUI | GPL-3.0 ([LICENSE am Commit](https://github.com/Comfy-Org/ComfyUI/blob/96489a738aa2b10cf8505d63348543d5d9e0595a/LICENSE)) |
| CUDA-Basis (`nvidia/cuda`) | Bedingungen von NVIDIA, angenommen mit dem Ziehen ([Docker Hub](https://hub.docker.com/r/nvidia/cuda)) |
| PyTorch und CUDA-Bibliotheken | BSD-3-Clause (PyTorch), Bedingungen von NVIDIA (Pakete `nvidia-*`) |
| dieses Rezept, die Skripte und das Dockerfile | Apache-2.0 |

## Weitere Wege

Für den DGX Spark gibt es auch fertige Abbilder aus der Gemeinschaft, zum Beispiel `sogni/comfy-worker-spark` auf
Docker Hub (linux/arm64, für GB10; eine Lizenz nennt die Seite nicht). Ein Rezept dafür kann gleichberechtigt neben
diesem stehen; es ist nicht Teil von A937.

## Für LAI

[`rezept.json`](rezept.json) ist schemagültig, aber noch nicht über LAI installierbar:

- Der Digest ist ein Platzhalter, bis der erste Bau gemessen ist.
- Ein Container-Rezept mit Adapter `comfyui` schickt ohne Optionen den Graphen `LaiImageGenerate`. Diesen Knoten hat
  nur das Abbild `ghcr.io/lai-system/engine-comfyui` mit LAI-Wrapper; ComfyUI selbst lehnt ihn mit 400
  (`missing_node_type`) ab. Container-Rezepte können nach dem heutigen Schema keine `adapter_optionen` tragen.
- Die eingebaute Vorlage `comfyui` des Helfers erlaubt nur `ghcr.io/lai-system/engine-comfyui`.

Als Dienst-Rezept (Adapter `comfyui`, `adapter_optionen` aus `comfyui/lai-adapter-optionen.json`, Gesundheit
`/system_stats`) passt die Schnittstelle. Dafür braucht die Gerätedatei von LAI.x eine lokale Adresse; `start.sh`
startet die Engine in einem internen Docker-Netz ohne veröffentlichten Port. Das Rezept ist im Lab noch nicht signiert.

Herkunft: [`HERKUNFT.md`](HERKUNFT.md).
