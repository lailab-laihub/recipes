# Herkunft: chat-qwen-27b

| Teil | Quelle | Stand |
|---|---|---|
| Modell | https://huggingface.co/Qwen/Qwen3.8-27B-FP8 | Revision `c3a462cc3d38cf351f3b26cbd763469eeb74ef81`, Prüfliste `pruefsummen/modell.sha256`, SHA-256 der Liste `672384adde9415939da5ed916b6d02e20352aab9158d58fb95cf273de6b82e9e` |
| Engine | https://github.com/vllm-project/vllm, Abbild `vllm/vllm-openai` | Digest `sha256:09532aaa219c2cb459dba6690d4aef3feafefff6299460fb3f0097ff5ddaf4d1` |
| `rezept.json` | LAI-Rezept `x/rezepte/chat-qwen-27b/rezept.json`, Version 2026.11.1 | unverändert übernommen |

Die Prüfsummenlisten entstehen aus der Dateiliste der Revision (`https://huggingface.co/api/models/<repo>/revision/<rev>?blobs=true`):
LFS-Dateien mit dem SHA-256 aus der API, kleine Dateien geladen und gehasht, Punktnamen ausgelassen, nach Bytes
sortiert, Format von `sha256sum`. Der SHA-256 der Liste ist der Prüflisten-Hash, den LAI in `quellen[].sha256`
erwartet. Abgeglichen am 14.12.2026: Die Liste ergibt denselben Hash wie das LAI-Rezept.

## Startskripte

`start.sh` und `stop.sh` hat das nextgen Lab geschrieben (Apache-2.0). Startparameter und Umgebung entsprechen der
eingebauten Engine-Vorlage `vllm` 2026.12.1 von LAI (`--served-model-name`, `--gpu-memory-utilization` aus der Spitze,
`--max-model-len`, `--max-num-seqs 16`, `VLLM_NO_USAGE_STATS=1`) und dem Schutzrahmen des LAI-Helfers.

## Messlauf

Noch keiner. Die Speicherangabe stammt aus dem LAI-Rezept vom 27.11.2026, ein Messlauf dazu ist nicht veröffentlicht.
