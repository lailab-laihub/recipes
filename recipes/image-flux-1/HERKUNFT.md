# Herkunft: bild-flux-schnell

| Teil | Quelle | Stand |
|---|---|---|
| Modell | https://huggingface.co/black-forest-labs/FLUX.1-schnell | Revision `169573f54945f633efbe126a40a5676b4228363c`, Prüfliste `pruefsummen/modell.sha256` (2 Dateien, 24,1 GB), SHA-256 der Liste `413cb583106d07f74bc6abbce1a5464e8ce83833979d217461bd8d8d94ad8b48` |
| Textkodierer | https://huggingface.co/comfyanonymous/flux_text_encoders | Revision `6af2a98e3f615bdfa612fbd85da93d1ed5f69ef5`, Prüfliste `pruefsummen/textkodierer.sha256` (3 Dateien, 10,0 GB), SHA-256 der Liste `682afb5cbda83db852f85ff7c38fb87d612cec168eaaf45dba1622877ebe802d` |
| Engine | https://github.com/Comfy-Org/ComfyUI | Tag `v0.48.0` = Commit `96489a738aa2b10cf8505d63348543d5d9e0595a` vom 09.12.2026 |
| Lizenz Engine | Datei `LICENSE` am Commit | GPL-3.0, SHA-256 `3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986`; Text `lizenzen/LICENSE-ComfyUI` |
| Lizenz Modell | Metadaten der Modellkarte (`license: apache-2.0`) | eine Lizenzdatei hat die Revision nicht; `rezept.json` nennt den Hash des Standardtexts der Apache License 2.0 (`cfc7749b…3d30`, wie `x/rezepte/bild-flux-schnell` in LAI); Text `lizenzen/LICENSE-2.0.txt`, am 15.12.2026 geholt von https://www.apache.org/licenses/LICENSE-2.0.txt (kein fester Stand), Hash passt |
| Abbild | auf dem Gerät gebaut nach `bau/BAUEN.md` | Basis `nvidia/cuda:13.0.3-base-ubuntu24.04@sha256:7c7413a5…a5c1`, 106 Pakete mit SHA-256 in `bau/anforderungen.txt`; Digest erst nach dem ersten gemessenen Bau |

Gelesen am 14.12.2026, nur lesend über HTTPS (GitHub-API, Hugging-Face-API, Registry von Docker Hub mit anonymem
Token, Index von download.pytorch.org).

## Prüflisten

Die Prüflisten nennen nur die Dateien, die ComfyUI lädt, nicht alle Dateien der Revision:

- **FLUX.1 schnell:** `flux1-schnell.safetensors` und `ae.safetensors`, SHA-256 aus der Dateiliste der API
  (`…/revision/<rev>?blobs=true`, LFS). Die Revision enthält daneben die Fassung für diffusers (Transformer in drei
  Teilen, Textkodierer, Tokenizer, zusammen rund 24 GB mehr), die ComfyUI nicht braucht. Hugging Face gibt alle Dateien
  dieses Repos erst nach Zustimmung zu den Zugangsbedingungen frei (`gated: auto`); kleine Dateien ließen sich deshalb
  ohne Zugang nicht hashen.
- **Textkodierer:** `clip_l.safetensors`, `t5xxl_fp16.safetensors` (LFS-Hash aus der API) und `README.md` (geladen und
  gehasht). Die Revision enthält daneben zwei FP8-Fassungen von T5-XXL; FP16 passt in 128 GB.

Sortiert nach Bytes (`LC_ALL=C`), Format von `sha256sum`.

## Was im Quellcode belegt ist (Commit `96489a7`)

| Punkt | Stelle |
|---|---|
| `POST /prompt` nimmt `{"prompt": <Graph>, "client_id"}`, Antwort `prompt_id`; Fehler 400 mit `node_errors` | `server.py:1166–1248` |
| Unbekannter `class_type` (etwa ein fehlender Zusatzknoten) ergibt `missing_node_type` und 400 | `execution.py:1277–1290` |
| `GET /history/{prompt_id}`, `GET /view` (Inhaltstyp aus der Dateiendung), `GET /system_stats` | `server.py:1153`, `:601–710`, `:776` |
| `SaveImage` legt das Ergebnis unter `outputs.<knoten>.images[]` ab | `nodes.py:1669` |
| Knoten des Workflows: `UNETLoader`, `DualCLIPLoader` (Typ `flux`), `VAELoader`, `CLIPTextEncode`, `ConditioningZeroOut`, `EmptySD3LatentImage`, `KSampler`, `VAEDecode`, `SaveImage` | `nodes.py:2078–2143`, `comfy_extras/nodes_sd3.py:40` |
| Verzeichnisse und Modellpfade: `--input-directory`, `--output-directory`, `--temp-directory`, `--user-directory`, `--extra-model-paths-config`; Datenbank im Nutzerordner | `comfy/cli_args.py:71–74`, `:266`, `:281`; `utils/extra_config.py:6–33` |
| `--offline`: keine Bezahl-Knoten, strenge Content-Security-Policy | `comfy/cli_args.py:223` |
| ComfyUI verlangt für NVIDIA PyTorch mit cu130 oder neuer | `README.md:86`, `:99` |

Die Workflows in `comfyui/` sind nur statisch geprüft: jeder `class_type` ist in ComfyUI am Commit vorhanden, jeder
Eingang gehört zu seinem Knoten, jede Verbindung zeigt auf einen Knoten des Graphen. Ausgeführt hat sie das Lab noch nicht.

## Startskripte, Dockerfile, Workflows

`start.sh`, `stop.sh`, `bau/Dockerfile`, `bau/pyproject.toml` und die Dateien in `comfyui/` hat das nextgen Lab
geschrieben (Apache-2.0). Aufbau und Schutzrahmen wie bei `stimmen-fish-speech`. Nicht ausgeführt, nur `DRY_RUN=1` und
`bash -n`.

## Messlauf

Noch keiner.
