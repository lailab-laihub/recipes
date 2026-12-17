# Herkunft: diktat-speaches-whisper

| Teil | Quelle | Stand |
|---|---|---|
| Modell | https://huggingface.co/Systran/faster-whisper-large-v3 | Revision `edaa852ec7e145841d8ffdb056a99866b5f0a478`, Prüfliste `pruefsummen/modell.sha256` (6 Dateien), SHA-256 der Liste `e76077ff9a927fc322269bcbc29a0ba37b93d97f01dfba78cd1258db270560cc` |
| Ursprung des Modells | https://huggingface.co/openai/whisper-large-v3 | umgewandelt von Systran nach CTranslate2 (laut Modellkarte) |
| Engine | https://github.com/speaches-ai/speaches | Release `v0.9.0-rc.3` vom 27.12.2025, Commit `24f209c90218187747a9205f0b84bc06b42ce775` |
| Abbild | `ghcr.io/speaches-ai/speaches:0.9.0-rc.3-cuda` | Manifest linux/arm64 `sha256:66cf848d7dabec48d55390a2137494e708d7c940704821425279feff50f959ee` (steht in `rezept.json`), Manifest linux/amd64 `sha256:2cfb45afcf7e2e97d58a076c12b20e34665af82419f70b9c08c976a9dfe9bbf8`, Index `sha256:f4eb14d1c53b19c5bd1f76d10ea9fc10288ceaf82dca09506d3f0ef92ee943de` |
| Basis des Abbilds | `nvidia/cuda:12.9.0-base-ubuntu24.04` | laut Workflow `docker-build-and-push.yaml` (Endung `-cuda`) und `CUDA_VERSION=12.9.0` in der Konfiguration des Abbilds |

Gelesen am 14.12.2026, nur lesend über HTTPS: die Registry von GitHub mit anonymem Token (`/v2/speaches-ai/speaches/tags/list`,
Index und Manifest), die Konfiguration des arm64-Abbilds (Nutzer `ubuntu`, `CMD uvicorn --factory speaches.main:create_app`,
Port 8000, erstellt 27.12.2025, 3,5 GiB Schichten) und der Quellcode am Commit oben. `latest-cuda` zeigt auf einen älteren
Stand (September 2025, CUDA 12.6.3) und ist deshalb nicht gewählt.

Die Prüfliste entsteht aus der Dateiliste der Revision (`https://huggingface.co/api/models/<repo>/revision/<rev>?blobs=true`):
LFS-Dateien mit dem SHA-256 aus der API, kleine Dateien geladen und gehasht, Punktnamen ausgelassen, nach Bytes sortiert,
Format von `sha256sum`. Dieselbe Methode ergibt für `chat-qwen-27b` genau dessen Liste. Die Liste enthält `README.md`,
weil Speaches die Modellkarte liest (`library_name: ctranslate2`, Kennzeichen `automatic-speech-recognition`).

## Was im Quellcode belegt ist

| Punkt | Stelle (Commit `24f209c`) |
|---|---|
| `GET /health` antwortet 200 mit `{"message": "OK"}`, auch mit API-Schlüssel ohne Anmeldung | `src/speaches/routers/misc.py:27`, `src/speaches/main.py:158` |
| `POST /v1/audio/transcriptions`: `file` und `model` Pflicht, `language`, `response_format` (Vorgabe `json`) | `src/speaches/routers/stt.py:121–142`, `src/speaches/dependencies.py:85` |
| Antwort `json` ist nur `{"text": …}`; Abschnitte und Sprache nur bei `verbose_json` | `src/speaches/executors/whisper.py:266–306` |
| Modelle nur aus dem Cache von Hugging Face (`HF_HUB_CACHE`, `models--…/snapshots/`) | `src/speaches/hf_utils.py`, `src/speaches/routers/utils.py:22` |
| Einstellungen über die Umgebung (`ENABLE_UI`, `STT_MODEL_TTL`, `WHISPER__COMPUTE_TYPE`, `API_KEY`) | `src/speaches/config.py` |
| VAD-Modell (Silero) liegt im Paket, kein zusätzlicher Download | `src/speaches/executors/silero_vad_v5.py:157` |

## Startskripte

`start.sh` und `stop.sh` hat das nextgen Lab geschrieben (Apache-2.0). Aufbau und Schutzrahmen wie bei `chat-qwen-27b`.
Nicht ausgeführt, nur `DRY_RUN=1` und `bash -n`. Ob Speaches den nur lesbaren Cache mit echten Dateien statt
Verweisen auf `blobs/` annimmt, zeigt erst der Lauf im Spark-Fenster (A938).

## Messlauf

Noch keiner.
