# Whisper large-v3 auf Speaches

Spracherkennung für Diktate: Whisper large-v3 von OpenAI in der faster-whisper-Fassung von Systran (CTranslate2),
ausgeführt mit dem offiziellen Abbild von [Speaches](https://github.com/speaches-ai/speaches) (`ghcr.io/speaches-ai/speaches`,
per Digest). Die Schnittstelle ist OpenAI-kompatibel (`POST /v1/audio/transcriptions`, `GET /v1/models`, `GET /health`).

## Voraussetzungen

- NVIDIA DGX Spark oder ein anderes Linux-Gerät mit NVIDIA-GPU (arm64 oder x86_64; das Rezept nennt den Digest für arm64)
- Docker mit NVIDIA Container Toolkit, Ihr Nutzer in der Gruppe `docker`
- `curl`, `sha256sum`, `flock`
- rund 8 GiB freier Speicher beim Start, rund 3,1 GB für das Modell, 3,7 GB für das Abbild
- beim ersten Start Internet: Hugging Face (Modell), GitHub Container Registry (Abbild)

## Starten

```sh
./start.sh              # lädt und prüft das Modell, holt das Abbild per Digest, startet die Engine
./start.sh neu          # anhalten und neu starten
./stop.sh               # anhalten; Modell und Abbild bleiben
DRY_RUN=1 ./start.sh    # nur den docker-Befehl zeigen
```

Am Ende nennt das Skript die Adresse, zum Beispiel `http://172.18.0.2:8000/v1/audio/transcriptions`. Als Modell
geben Sie `Systran/faster-whisper-large-v3` an:

```sh
curl http://172.18.0.2:8000/v1/audio/transcriptions \
  -F model=Systran/faster-whisper-large-v3 -F language=de -F file=@diktat.wav
```

Die Engine hängt an einem internen Docker-Netz und ist nur von diesem Rechner aus erreichbar.

Was `start.sh` tut:

1. Lädt jede Datei der Modellrevision `Systran/faster-whisper-large-v3@edaa852` von Hugging Face und prüft sie gegen
   [`pruefsummen/modell.sha256`](pruefsummen/modell.sha256).
2. Legt die Dateien im Cache-Aufbau von Hugging Face ab (`models--Systran--faster-whisper-large-v3/snapshots/<revision>/`
   und `refs/main`). Speaches findet Modelle nur dort; ein flacher Ordner reicht nicht. Der Cache ist im Container nur
   lesbar, Speaches lädt nichts nach (`HF_HUB_OFFLINE=1`).
3. Holt `ghcr.io/speaches-ai/speaches@sha256:66cf848d…` (Tag `0.9.0-rc.3-cuda`, linux/arm64).
4. Startet den Container im Schutzrahmen: internes Netz, eigener Nutzer statt root, `--cap-drop ALL`,
   `no-new-privileges`, Dateisystem schreibgeschützt bis auf `/work` und `/tmp`, Modell nur lesbar. Die Weboberfläche
   von Speaches ist aus (`ENABLE_UI=false`).
5. Wartet auf `/health` und schickt eine Sekunde Stille als Probe; dabei lädt Speaches das Modell in den Speicher und
   behält es (`STT_MODEL_TTL=-1`).

## Einstellungen

| Variable | Vorgabe | Bedeutung |
|---|---|---|
| `RECHENART` | `default` | `compute_type` von faster-whisper, etwa `float16` oder `int8_float16` |
| `MINDEST_FREI_GIB` | 8 | Start nur, wenn so viel Speicher frei ist (`SPEICHER_PRUEFEN=0` startet trotzdem) |
| `SPEICHER_GRENZE_GIB` | leer | Obergrenze des Containers |
| `WARTEN_S` | 600 | so lange wartet das Skript auf `/health` |
| `DATEN_DIR` | `~/.local/share/nextgen-lab` | Modelle (`hf-cache/`) und Arbeitsordner |

## Messwerte

Noch nicht gemessen. 4 GiB in Ruhe und 6 GiB Spitze sind eine Schätzung aus der Größe des Modells. Ob die
CUDA-Teile des Abbilds (CUDA 12.9.0) auf dem GB10 laufen, zeigt erst der Messlauf. Siehe [`messwerte.json`](messwerte.json).

## Lizenzen

Sie nehmen die Lizenzen selbst an. Das Lab liefert das Rezept, keine Modellgewichte und kein Abbild.

| Bestandteil | Lizenz |
|---|---|
| Modell Whisper large-v3 (faster-whisper, Systran) | MIT ([Modellkarte der Revision](https://huggingface.co/Systran/faster-whisper-large-v3/blob/edaa852ec7e145841d8ffdb056a99866b5f0a478/README.md)); Ursprung [openai/whisper-large-v3](https://huggingface.co/openai/whisper-large-v3) |
| Speaches | MIT ([LICENSE](https://github.com/speaches-ai/speaches/blob/24f209c90218187747a9205f0b84bc06b42ce775/LICENSE)) |
| CUDA-Basis im Abbild (`nvidia/cuda`) | Bedingungen von NVIDIA, angenommen mit dem Ziehen ([Docker Hub](https://hub.docker.com/r/nvidia/cuda)) |
| dieses Rezept und die Skripte | Apache-2.0 |

## Für LAI

[`rezept.json`](rezept.json) nutzt den Adapter `stt` von LAI.x. Dessen Anfrage passt zu Speaches ohne Änderung:
`POST /v1/audio/transcriptions` als multipart mit `model`, `language` und `file`, Antwort `{"text": …}`,
Gesundheit über `/health`. Belegt ist das mit einem Test gegen eine Attrappe in Speaches-Form, nicht mit einem echten Lauf.

Zwei Einschränkungen:

- **Über den Helfer noch nicht installierbar.** Der Helfer startet Container mit dem Adapter `stt` über seine
  eingebaute Vorlage. Sie erlaubt nur das Abbild `ghcr.io/lai-system/engine-stt` und gibt Startargumente für den
  LAI-Wrapper mit (`--model-dir …`), die Speaches nicht kennt. Dafür braucht es eine eigene, signierte Vorlage für
  Speaches (folgt mit der Signatur im Lab).
- Speaches liefert in der Vorgabe `json` nur den Text, keine Abschnitte mit Zeiten und keine erkannte Sprache.

Als Dienst auf dem Gerät spricht LAI.x Speaches ebenfalls ohne Änderung an (Dienst-Rezept mit Adapter `stt`,
Gesundheit `/health`). Die Gerätedatei von LAI.x nimmt aber nur Adressen auf 127.0.0.1, `::1` oder `localhost` an;
`start.sh` startet die Engine in einem internen Docker-Netz ohne veröffentlichten Port. Dafür fehlt also noch ein
Startweg mit lokalem Port. Das Rezept ist im Lab noch nicht signiert.

Herkunft: [`HERKUNFT.md`](HERKUNFT.md).
