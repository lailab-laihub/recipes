# Fish Audio Drama 3 auf TensorFold (DGX Spark)

Sprachausgabe und Stimmklon mit **Fish Audio Drama 3** (35 Mrd. MoE-Parameter, 3 Mrd. aktiv je Token, alle 10.240 Experten in Block-FP8) über **TensorFold** (`tensorfold-native`, `feat/drama3-gb10-optimized` für Blackwell `sm_121` auf `aarch64`).

Schnittstellen: OpenAI `POST /v1/audio/speech` (MP3, WAV, Opus, PCM), `GET /health`, `GET /v1/models` sowie Stimmverwaltung unter `/v1/voices`.

`start.sh` baut das Container-Abbild beim ersten Start direkt auf dem Gerät aus Commit `d51c958b` ([`bau/BAUEN.md`](bau/BAUEN.md)).

## Lizenz

Fish Audio Drama 3 steht unter der **Fish Audio Community License, Version 1.0** ([Volltext](https://huggingface.co/fishaudio/drama-3/blob/78e5ab79e49aa9a25abe8799eff2c4d73a1c3216/LICENSE), SHA-256 `733a3244…c823e`). `start.sh` zeigt den Hinweis und startet erst nach expliziter Annahme mit `LIZENZ_ANGENOMMEN=fish-audio-community-1.0`. Die Engine **TensorFold** und dieses Rezept stehen unter Apache-2.0.

## Voraussetzungen

- NVIDIA DGX Spark (ARM64 `aarch64`, Blackwell `sm_121`) oder Linux-Host mit CUDA-13-fähiger GPU
- Docker mit NVIDIA Container Toolkit und BuildKit, Nutzer in der Gruppe `docker`
- `curl`, `sha256sum`, `flock`
- rund 46 GiB freier Arbeitsspeicher beim Start (`MINDEST_FREI_GIB=46`) und rund 42 GB Plattenplatz für das Modell

## Starten

```sh
LIZENZ_ANGENOMMEN=fish-audio-community-1.0 ./start.sh   # lädt Drama 3, baut TensorFold einmalig, startet & prüft /v1/audio/speech
./start.sh neu                                          # anhalten und neu starten
./stop.sh                                               # anhalten; Modell, Abbild und Stimmen bleiben erhalten
DRY_RUN=1 ./start.sh                                    # nur den docker-Befehl zeigen
```

Beispielanfrage gegen den laufenden Endpunkt:

```sh
curl http://172.18.0.2:8000/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model":"fishaudio/drama-3","input":"Guten Tag aus dem nextgen Lab.","response_format":"wav"}' -o gruss.wav
```

## Einstellungen

| Variable | Vorgabe | Bedeutung |
|---|---|---|
| `DENSE_FP8` | `all` | per-128-Block-FP8 auf Dense-/Audio-Tower-Projektionen (`0` für reinen v1.4.2-Betrieb) |
| `PREFILL_ROWS` | `128` | gebatchter Prompt-Prefill für schnelle Stimmreferenz-Verarbeitung |
| `REFERENCE_CACHE` | `16` | In-VRAM-Cache-Slots für encodierte Referenzstimmen (KV + DeltaNet-State) |
| `PARALLEL` | `4` | maximale gleichzeitige Streams (`--parallel`) |
| `MINDEST_FREI_GIB` | `46` | Mindest-Speicher beim Start (`SPEICHER_PRUEFEN=0` deaktiviert die Prüfung) |
| `ABBILD` | leer | eigenes gepinntes Abbild (`repo@sha256:…` oder `sha256:…`) statt lokalem Bau |
| `DATEN_DIR` | `~/.local/share/nextgen-lab` | Ablageort für Modelle und Stimm-Cache |
