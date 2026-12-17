# Herkunft: video-wan-2-1

| Teil | Quelle | Stand |
|---|---|---|
| Modell | https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged | Revision `d6258323e18f14c60d37899da97ca555f3118259`, Prüfliste `pruefsummen/modell.sha256` (4 Dateien, 40,2 GB), SHA-256 der Liste `59826837b58bd6c4897ca1ce408ddf852ba5b4a2632bab243334e2f20c523261` |
| Original | https://huggingface.co/Wan-AI/Wan2.1-T2V-14B | Revision `a064a6c71f5be440641209c07bf2a5ce7a2ff5e4`; Gewichte dort in sechs Teilen und Textkodierer als `.pth`, die ComfyUI so nicht lädt |
| Lizenz Modell | `LICENSE.txt` im Original | Apache-2.0, SHA-256 `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4`; Text `lizenzen/LICENSE.txt` |
| Engine | https://github.com/Comfy-Org/ComfyUI | Tag `v0.48.0` = Commit `96489a738aa2b10cf8505d63348543d5d9e0595a` vom 09.12.2026 |
| Lizenz Engine | Datei `LICENSE` am Commit | GPL-3.0, SHA-256 `3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986`; Text `lizenzen/LICENSE-ComfyUI` |
| Abbild | auf dem Gerät gebaut nach `bau/BAUEN.md` (gleich wie `bild-flux-schnell`) | Basis `nvidia/cuda:13.0.3-base-ubuntu24.04@sha256:7c7413a5…a5c1`, 106 Pakete mit SHA-256; Digest erst nach dem ersten gemessenen Bau |

Gelesen am 14.12.2026, nur lesend über HTTPS.

## Prüfliste

Die Neuverpackung enthält über 30 Dateien der Familie Wan 2.1 (Bild zu Video, VACE, Fun, FP8-Fassungen …, zusammen
mehrere hundert GB). Die Prüfliste nennt nur, was dieses Rezept lädt: `wan2.1_t2v_14B_bf16.safetensors`,
`umt5_xxl_fp16.safetensors`, `wan_2.1_vae.safetensors` (SHA-256 aus der Dateiliste der API, LFS) und `README.md`
(geladen und gehasht). Sortiert nach Bytes, Format von `sha256sum`.

Die Prüfsummen gelten für die Neuverpackung von Comfy Org. Ob ihre Gewichte bitgleich aus dem Original stammen, lässt
sich nicht über Hashes zeigen, weil die Dateien anders zugeschnitten sind; die Modellkarte nennt
`Wan-AI/Wan2.1-T2V-14B` als Grundlage.

## Was im Quellcode belegt ist (Commit `96489a7`)

| Punkt | Stelle |
|---|---|
| `EmptyHunyuanLatentVideo`: `length` mit Schritt 4, latente Länge `(length − 1) // 4 + 1` | `comfy_extras/nodes_hunyuan.py:43–63` |
| `CLIPLoader` mit Typ `wan` (UMT5-XXL) | `nodes.py:1017–1042` |
| `CreateVideo` (Bilder und `fps` zu Video), `SaveVideo` mit `format: mp4` und Codec `h264` | `comfy_extras/nodes_video.py:137–240` |
| `SaveVideo` legt das Ergebnis unter `outputs.<knoten>.images[]` mit `animated: [true]` ab | `comfy_api/latest/_ui.py:430–431` |
| Untereingänge dynamischer Auswahlfelder heißen `format.codec` | `comfy_api/latest/_io.py:1092–1098`, `:1273–1289` |
| `/view` setzt den Inhaltstyp aus der Endung (`.mp4` → `video/mp4`) | `server.py:708–711` |

PyAV schreibt MP4 über FFmpeg, dessen Voreinstellung die Marke `isom` ist; die steht in der Positivliste von LAI.x (`x/daten/adapter.json`). Ob das Rad
von PyAV für aarch64 H.264 kodieren kann, zeigt erst der Messlauf.

Die Workflows in `comfyui/` sind nur statisch geprüft (Knoten vorhanden, Eingänge passend, Verbindungen gültig).

## Startskripte, Dockerfile, Workflows

Vom nextgen Lab geschrieben (Apache-2.0), aus `bild-flux-schnell` abgeleitet. Nicht ausgeführt, nur `DRY_RUN=1` und
`bash -n`.

## Messlauf

Noch keiner.
