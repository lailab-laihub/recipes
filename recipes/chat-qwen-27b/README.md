# Qwen3.8 27B (FP8) auf vLLM

Dichtes Chat-Modell mit 27 Mrd. Parametern in FP8 von Qwen, ausgeführt mit dem offiziellen Abbild von vLLM
(`vllm/vllm-openai`, per Digest). Die Schnittstelle ist OpenAI-kompatibel (`/v1/chat/completions`, `/v1/models`,
`/health`).

## Voraussetzungen

- NVIDIA DGX Spark oder ein anderes Linux-Gerät mit NVIDIA-GPU, für das es das Abbild gibt
- Docker mit NVIDIA Container Toolkit, Ihr Nutzer in der Gruppe `docker`
- `curl`, `sha256sum`, `flock`
- rund 48 GiB freier Speicher beim Start, rund 31 GB für das Modell
- beim ersten Start Internet: Hugging Face (Modell), Docker Hub (Abbild)

## Starten

```sh
./start.sh              # lädt und prüft das Modell, holt das Abbild per Digest, startet die Engine
./start.sh neu          # anhalten und neu starten
./stop.sh               # anhalten; Modell und Abbild bleiben
DRY_RUN=1 ./start.sh    # nur den docker-Befehl zeigen
```

Am Ende nennt das Skript die Adresse, zum Beispiel `http://172.18.0.2:8000/v1`, Modellname `Qwen/Qwen3.8-27B-FP8`.
Die Engine hängt an einem internen Docker-Netz und ist nur von diesem Rechner aus erreichbar. Wer sie im eigenen
Netz anbieten will, setzt selbst einen Proxy davor.

Was `start.sh` tut:

1. Lädt jede Datei der Modellrevision `Qwen/Qwen3.8-27B-FP8@c3a462c` von Hugging Face und prüft sie gegen
   [`pruefsummen/modell.sha256`](pruefsummen/modell.sha256).
2. Holt `vllm/vllm-openai@sha256:09532aaa…`.
3. Startet den Container im Schutzrahmen: internes Netz, eigener Nutzer statt root, `--cap-drop ALL`,
   `no-new-privileges`, Dateisystem schreibgeschützt bis auf `/work` und `/tmp`, Modell nur lesbar.
4. Wartet auf `/health` und schickt eine Probeanfrage.

## Einstellungen

Vorgaben wie im LAI-Rezept, änderbar über die Umgebung:

| Variable | Vorgabe | Bedeutung |
|---|---|---|
| `KONTEXT` | 32768 | Kontext je Anfrage in Token (`--max-model-len`) |
| `PARALLEL` | 16 | gleichzeitige Anfragen (`--max-num-seqs`) |
| `SPITZE_GIB` | 44 | daraus der GPU-Anteil wie in LAI: (Spitze − 4 GiB) geteilt durch den gesamten Speicher |
| `SPEICHER_GRENZE_GIB` | leer | Obergrenze des Containers |
| `DATEN_DIR` | `~/.local/share/nextgen-lab` | Modelle und Arbeitsordner |

## Messwerte

Noch nicht gemessen. Die Speicherangabe (43 GiB in Ruhe, 44 GiB Spitze) stammt aus dem LAI-Rezept vom 27.11.2026;
ein Messlauf dazu ist nicht veröffentlicht. Siehe [`messwerte.json`](messwerte.json).

## Lizenzen

Sie nehmen die Lizenzen selbst an. Das Lab liefert das Rezept, keine Modellgewichte und kein Abbild.

| Bestandteil | Lizenz |
|---|---|
| Modell Qwen3.8 27B FP8 | Apache-2.0 ([LICENSE der Revision](https://huggingface.co/Qwen/Qwen3.8-27B-FP8/blob/c3a462cc3d38cf351f3b26cbd763469eeb74ef81/LICENSE)) |
| vLLM | Apache-2.0 ([LICENSE](https://github.com/vllm-project/vllm/blob/main/LICENSE)) |
| dieses Rezept und die Skripte | Apache-2.0 |

## Für LAI

[`rezept.json`](rezept.json) ist das LAI-Rezept `chat-qwen-27b` 2026.11.1, unverändert übernommen: Adapter `vllm`,
Abbild per Digest, Modell mit Revision und Prüfliste. `quellen[0].sha256` ist der SHA-256 von
`pruefsummen/modell.sha256`. Das Rezept ist im Lab noch nicht signiert.

Herkunft: [`HERKUNFT.md`](HERKUNFT.md).
