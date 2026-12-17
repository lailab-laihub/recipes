# Wan 2.1 Text zu Video 14B auf ComfyUI

Kurze Videos aus Text mit Wan 2.1 T2V 14B von Wan-AI (14 Mrd. Parameter), ausgeführt mit
[ComfyUI](https://github.com/Comfy-Org/ComfyUI). Vorgabe sind 832 × 480 Bildpunkte, 16 Bilder je Sekunde und
30 Schritte. Schnittstelle ist die API von ComfyUI: `POST /prompt` mit einem Workflow, dann
`GET /history/<prompt_id>` und `GET /view` für die MP4-Datei.

ComfyUI baut das Gerät selbst, genau wie bei [`bild-flux-schnell`](../bild-flux-schnell/): gleicher Commit, gleiche
Dateien in [`bau/`](bau/BAUEN.md), dasselbe Abbild. Ist es schon gebaut, startet dieses Rezept ohne neuen Bau.

## Welche Größe und warum

Wan 2.1 gibt es für Text zu Video mit 1,3 und mit 14 Mrd. Parametern. Dieses Rezept nimmt **14B in BF16**:

- Die Dateien brauchen zusammen 37,4 GiB: Modell 26,6 GiB, Textkodierer UMT5-XXL in FP16 10,6 GiB, VAE 0,2 GiB.
- Mit den Zwischenwerten für 480p schätzen wir die Spitze auf rund 60 GiB. Das passt in die 128 GB Unified Memory des
  DGX Spark mit Abstand, ohne Quantisierung und ohne Auslagern auf die CPU.
- 14B ist das größte Modell von Wan 2.1 für Text zu Video; 128 GB lassen es ungekürzt zu. 1,3B passt ebenso und
  rechnet schneller. Ein Rezept für 1,3B oder für die FP8-Fassungen von 14B kann gleichberechtigt daneben stehen.
- 720p kann 14B ebenfalls; die Rechenzeit steigt deutlich. Die Vorgabe bleibt 480p, bis der Messlauf Zeiten zeigt.

## Lizenz

Wan 2.1 steht unter der **Apache License 2.0**
([LICENSE.txt](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B/blob/a064a6c71f5be440641209c07bf2a5ce7a2ff5e4/LICENSE.txt),
SHA-256 `c71d239d…0ab4`). Die Dateien kommen aus
[Comfy-Org/Wan_2.1_ComfyUI_repackaged](https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged), einer
Neuverpackung für ComfyUI (ein Dateiblock statt sechs Teile), laut Modellkarte ebenfalls Apache-2.0. Eine Annahme vor
dem Laden verlangen weder die Lizenz noch Hugging Face.

## Voraussetzungen

- NVIDIA DGX Spark oder ein anderes Linux-Gerät mit NVIDIA-GPU (arm64), Treiber 580 oder neuer
- Docker mit NVIDIA Container Toolkit und BuildKit, Ihr Nutzer in der Gruppe `docker`
- `curl`, `sha256sum`, `flock`, `git`
- rund 66 GiB freier Speicher beim Start, rund 40 GB für die Modelldateien, Platz für den Bau des Abbilds
- beim ersten Start Internet: Hugging Face, GitHub, Docker Hub, PyPI und download.pytorch.org

## Starten

```sh
./start.sh            # lädt und prüft das Modell, baut das Abbild einmalig, startet, erzeugt ein Probevideo
./start.sh neu        # anhalten und neu starten
./stop.sh             # anhalten; Modell, Abbild und Ergebnisse bleiben
DRY_RUN=1 ./start.sh  # nur den docker-Befehl zeigen
```

Das Probevideo (33 Einzelbilder, gut 2 Sekunden) kann auf dem GB10 viele Minuten dauern; `WARTEN_S` begrenzt das
Warten. Die Videos liegen in `~/.local/share/nextgen-lab/arbeit/video-wan-2-1/output/`.

Was `start.sh` tut:

1. Lädt die Dateien aus `Comfy-Org/Wan_2.1_ComfyUI_repackaged@d625832` und prüft sie gegen
   [`pruefsummen/modell.sha256`](pruefsummen/modell.sha256).
2. Baut das Abbild nach [`bau/BAUEN.md`](bau/BAUEN.md), falls es fehlt, oder nimmt `ABBILD=…`.
3. Startet den Container im selben Schutzrahmen wie `bild-flux-schnell`; die Modellordner stehen in
   [`comfyui/modellpfade.yaml`](comfyui/modellpfade.yaml).
4. Wartet auf `/system_stats` und erzeugt ein Probevideo mit [`comfyui/workflow.json`](comfyui/workflow.json).

## Workflows

| Datei | Zweck |
|---|---|
| [`comfyui/workflow.json`](comfyui/workflow.json) | Beispiel im API-Format, direkt für `POST /prompt`: 832 × 480, 33 Einzelbilder, 16 Bilder/s, 30 Schritte, `uni_pc`, CFG 6, MP4 mit H.264 über `CreateVideo` und `SaveVideo` |
| [`comfyui/lai-adapter-optionen.json`](comfyui/lai-adapter-optionen.json) | derselbe Graph mit Platzhaltern für LAI, Bauart `arbeitsablauf-video`: `{length}` = 4 · n + 1 Einzelbilder aus der Dauer (1 bis 10 s, Vorgabe 4 s), `{fps}` = 16, 3 Formate |

Wan 2.1 erwartet eine Bildzahl der Form 4 · n + 1 (`EmptyHunyuanLatentVideo` rechnet mit `(length − 1) / 4 + 1`
Zeitschritten). Der negative Text ist der aus dem Beispiel von Comfy Org.

## Einstellungen

| Variable | Vorgabe | Bedeutung |
|---|---|---|
| `MINDEST_FREI_GIB` | 66 | Start nur, wenn so viel Speicher frei ist (`SPEICHER_PRUEFEN=0` startet trotzdem) |
| `SPEICHER_GRENZE_GIB` | leer | Obergrenze des Containers |
| `WARTEN_S` | 3600 | so lange wartet das Skript auf `/system_stats` und auf das Probevideo |
| `ABBILD` | leer | eigenes Abbild statt Bau |
| `DATEN_DIR` | `~/.local/share/nextgen-lab` | Modelle, Bau und Arbeitsordner |
| `HF_TOKEN` | leer | nur falls Hugging Face es verlangt; wird nie ausgegeben |

## Messwerte

Noch nicht gemessen und noch nicht gebaut. 40 GiB in Ruhe und 60 GiB Spitze sind eine Schätzung. Gemessen werden
Ladezeit, Speicher und Sekunden je Video; Token gibt es bei Videos nicht. Siehe [`messwerte.json`](messwerte.json).

## Lizenzen

| Bestandteil | Lizenz |
|---|---|
| Modell Wan 2.1 T2V 14B | Apache-2.0 ([LICENSE.txt der Revision](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B/blob/a064a6c71f5be440641209c07bf2a5ce7a2ff5e4/LICENSE.txt)) |
| Neuverpackung für ComfyUI | Apache-2.0 laut [Modellkarte](https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged) |
| ComfyUI | GPL-3.0 ([LICENSE am Commit](https://github.com/Comfy-Org/ComfyUI/blob/96489a738aa2b10cf8505d63348543d5d9e0595a/LICENSE)) |
| CUDA-Basis (`nvidia/cuda`) | Bedingungen von NVIDIA, angenommen mit dem Ziehen ([Docker Hub](https://hub.docker.com/r/nvidia/cuda)) |
| PyTorch und CUDA-Bibliotheken | BSD-3-Clause (PyTorch), Bedingungen von NVIDIA (Pakete `nvidia-*`) |
| dieses Rezept, die Skripte und das Dockerfile | Apache-2.0 |

## Weitere Wege

Fertige Abbilder aus der Gemeinschaft für den DGX Spark gibt es ebenfalls, zum Beispiel `sogni/comfy-worker-spark`
(linux/arm64, für GB10; eine Lizenz nennt die Seite nicht). Ein Rezept dafür kann gleichberechtigt daneben stehen.

## Für LAI

[`rezept.json`](rezept.json) ist schemagültig, aber noch nicht über LAI installierbar:

- Der Digest ist ein Platzhalter, bis der erste Bau gemessen ist.
- Ein Container-Rezept mit Adapter `comfyui` schickt ohne Optionen den Graphen `LaiVideoGenerate`, den ComfyUI selbst
  nicht kennt (400, `missing_node_type`). Container-Rezepte können keine `adapter_optionen` tragen, und die eingebaute
  Vorlage erlaubt nur `ghcr.io/lai-system/engine-comfyui`.
- Seit A937 kennt LAI.x für Dienst-Rezepte die Bauart `arbeitsablauf-video`. Mit den Optionen aus
  `comfyui/lai-adapter-optionen.json` spricht LAI.x dieses ComfyUI direkt an. Dafür fehlt noch ein Startweg mit lokalem
  Port, denn die Gerätedatei nimmt nur `127.0.0.1`, `::1` oder `localhost` an.

Herkunft: [`HERKUNFT.md`](HERKUNFT.md).
