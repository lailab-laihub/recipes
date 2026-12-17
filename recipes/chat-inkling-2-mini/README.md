# Inkling 2 Mini Derisked auf TensorFold

Chat-Modell Inkling 2 Mini in der Fassung „Derisked“ von Blackfrost AI, ausgeführt mit TensorFolds Zig-Engine
(`tensorfold-native`) auf einem NVIDIA DGX Spark. Mixture of Experts mit 26,4 Mrd. Parametern, davon 3,4 Mrd. aktiv.
Dazu der Drafter Inkling-2-Mini-DFlash2 für spekulatives Dekodieren und die Bildeingabe des Modells.

Derisked ist vom Original abgeleitet; die meisten Sicherheits-Ablehnungen sind entfernt. Behandeln Sie Ausgaben als
ungeprüft. Das Original von Thinking Machines steht mit gleicher Engine und gleichen Einstellungen als eigenes Rezept
daneben: [`chat-inkling-2-mini-original`](../chat-inkling-2-mini-original/). Sie wählen.

Die Schnittstelle ist OpenAI-kompatibel (`/v1/chat/completions`, `/v1/models`, `/health`).

## Voraussetzungen

- NVIDIA DGX Spark oder ein anderes Linux-Gerät mit Blackwell-GPU (`sm_121`), ARM64
- Docker mit NVIDIA Container Toolkit, Ihr Nutzer in der Gruppe `docker`
- `curl`, `git`, `sha256sum`, `flock`
- rund 40 GiB freier Speicher beim Start, rund 22 GB für Modell und Drafter, rund 40 GB für den Bau des Abbilds
- beim ersten Start Internet: Hugging Face (Modell), GitHub (Bauweg), `nvcr.io` (Basisabbild)

## Starten

```sh
./start.sh              # lädt und prüft das Modell, baut beim ersten Mal das Abbild, startet die Engine
./start.sh neu          # anhalten und neu starten
./stop.sh               # anhalten; Modell und Abbild bleiben
DRY_RUN=1 ./start.sh    # nur den docker-Befehl zeigen
```

Am Ende nennt das Skript die Adresse, zum Beispiel `http://172.18.0.2:8000/v1`, Modellname
`Inkling-2-Mini-Derisked`. Die Engine hängt an einem internen Docker-Netz und ist nur von diesem Rechner aus
erreichbar. Wer sie im eigenen Netz anbieten will, setzt selbst einen Proxy davor.

Was `start.sh` tut:

1. Lädt jede Datei der Modellrevision `Blackfrost-AI/Inkling-2-Mini-Derisked@c352150` und des Drafters
   `incoai/Inkling-2-Mini-DFlash2@4f9088e` von Hugging Face und prüft sie gegen
   [`pruefsummen/modell.sha256`](pruefsummen/modell.sha256) und [`pruefsummen/drafter.sha256`](pruefsummen/drafter.sha256).
2. Holt das Rezept von MiaAI-Lab am Commit `3c1c460`, prüft den Patches-Hash `1cc8894236e5`, holt die Basis
   `nvcr.io/nvidia/pytorch:26.07-py3` per Digest und baut mit Mias `scripts/prepare.sh` das Abbild. Das dauert beim
   ersten Mal rund eine Stunde. Mit `ABBILD=repo@sha256:…` nehmen Sie stattdessen ein fertiges Abbild.
3. Startet den Container im Schutzrahmen: internes Netz, eigener Nutzer statt root, `--cap-drop ALL`,
   `no-new-privileges`, Dateisystem schreibgeschützt bis auf `/work` und `/tmp`, Modell und Drafter nur lesbar.
4. Wartet auf `/health` und schickt eine Probeanfrage.

Das gemessene Abbild (`sha256:3e4a283c…`) ist nicht öffentlich. Ein eigener Bau aus demselben Bauweg bekommt einen
anderen Digest; das Skript prüft deshalb den Patches-Hash im Label `tf.patches`.

## Einstellungen

Vorgaben wie im Messlauf, änderbar über die Umgebung:

| Variable | Vorgabe | Bedeutung |
|---|---|---|
| `KONTEXT` | 32768 | Kontext je Anfrage in Token |
| `PARALLEL` | 2 | gleichzeitige Anfragen |
| `MAX_TOKENS` | 8192 | Höchstlänge einer Antwort |
| `DENKEN` | 1 | Denkmodus (`--thinking`) |
| `DRAFTER` | 1 | Drafter DFlash2; 0 startet ohne |
| `BILD` | 1 | Bildeingabe (`--vision`) |
| `KV_CACHE` | fp8 | `fp8` oder `bf16` |
| `SPEICHER_RESERVE_GIB` | 9 | Speicher, den TensorFold frei lässt |
| `SPEICHER_GRENZE_GIB` | leer | Obergrenze des Containers; leer wie im Messlauf |
| `DATEN_DIR` | `~/.local/share/nextgen-lab` | Modelle, Arbeitsordner, Bau |

## Messwerte

Ein Messlauf am 03.12.2026 auf einem DGX Spark (GB10, 128 GB) mit den Vorgaben oben und `reasoning_effort: low`,
eine Chat-Anfrage auf Deutsch. Alle Werte in [`messwerte.json`](messwerte.json).

| Wert | Ergebnis |
|---|---|
| Laden bis bereit | 30,4 s |
| Speicher in Ruhe | rund 29 GiB |
| Zeit bis zum ersten Token | 0,18 s |
| Geschwindigkeit | 64,9 Token/s |
| Spitze unter Last | nicht gemessen |

## Lizenzen

Sie nehmen die Lizenzen selbst an. Das Lab liefert das Rezept, keine Modellgewichte und kein Abbild.

| Bestandteil | Lizenz |
|---|---|
| Modell Inkling 2 Mini Derisked | Bedingungen des Originals: Apache-2.0 mit der [Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/) von Thinking Machines; auf Hugging Face als „other“ geführt ([Modellkarte](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked)) |
| Drafter Inkling-2-Mini-DFlash2 | Apache-2.0 ([Modellkarte](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)) |
| TensorFold mit den Patches von MiaAI-Lab | Apache-2.0, ältere Teile MIT ([NOTICE](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold/blob/3c1c460cc9e0d1aeee97060f99c76ea45c8de92d/NOTICE)) |
| Basisabbild `nvcr.io/nvidia/pytorch:26.07-py3` | [NVIDIA Software License Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-software-license-agreement/) und [Product-Specific Terms for NVIDIA AI Products](https://www.nvidia.com/en-us/agreements/enterprise-software/product-specific-terms-for-ai-products/); gilt mit dem Start des Abbilds |
| dieses Rezept und die Skripte | Apache-2.0 |

## Für LAI

[`rezept.json`](rezept.json) beschreibt dasselbe Rezept für LAI: Engine-Vorlage `tensorfold` 2026.12.1, Abbild per
Digest, Modell und Drafter als Quellen mit Revision und Prüfliste. `quellen[].sha256` ist der SHA-256 der jeweiligen
Datei in `pruefsummen/`. Das Rezept ist noch nicht signiert. Die Bildeingabe schaltet LAI über die Vorlage nur für
Bild-Fähigkeiten frei; das Rezept führt sie deshalb nicht, `start.sh` startet mit `--vision`.

Herkunft aller Teile: [`HERKUNFT.md`](HERKUNFT.md).
