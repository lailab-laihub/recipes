# Herkunft: chat-inkling-2-mini-original

## Modell

| Teil | Quelle | Stand |
|---|---|---|
| Modell | https://huggingface.co/thinkingmachines/Inkling-2-Mini | Revision `7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6` (dieselbe, die Mias `scripts/fetch.sh` festlegt), Prüfliste `pruefsummen/modell.sha256`, SHA-256 der Liste `af280d7391953255cb7b09f845c58dc615c8446b548f2bbb895fc3591bbac57c` |
| Lizenz Modell | Modellkarte der Revision: `license: apache-2.0`, `license_link` auf https://www.apache.org/licenses/LICENSE-2.0; eine Lizenzdatei hat die Revision nicht | `lizenzen/LICENSE-2.0.txt`, am 15.12.2026 geholt von https://www.apache.org/licenses/LICENSE-2.0.txt (kein fester Stand), SHA-256 `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`, in `rezept.json` als `lizenz.text_sha256` nachgetragen (A947b). Die Model Acceptable Use Policy (https://thinkingmachines.ai/model-acceptable-use-policy/) gibt es nur als Webseite ohne festen Stand (zwei Abrufe, zwei Hashes); sie liegt nicht als Text bei und ist nicht Teil der Annahme (offen, Bericht A947b). |
| Drafter | https://huggingface.co/incoai/Inkling-2-Mini-DFlash2 | Revision `4f9088ea66c21f2b99ed657d1941c306b03e84d2`, Prüfliste `pruefsummen/drafter.sha256`, SHA-256 der Liste `e906253c5a1098656dbbcb3beb97a202b2144c986a4d83434494ec1d2bea7ed2` |

Die Prüfsummenlisten entstehen aus der Dateiliste der Revision (`https://huggingface.co/api/models/<repo>/revision/<rev>?blobs=true`):
LFS-Dateien mit dem SHA-256 aus der API, kleine Dateien geladen und gehasht, Punktnamen ausgelassen, nach Bytes
sortiert, Format von `sha256sum`. Der SHA-256 der Liste ist der Prüflisten-Hash, den LAI in `quellen[].sha256`
erwartet. Abgeglichen am 14.12.2026: Der Weg ist an zwei bekannten Rezepten bestätigt (Inkling 2 Mini Derisked und Qwen3.8 27B ergeben die
Hashes der LAI-Rezepte). Für dieses Modell und den Drafter ist der Hash so gerechnet, auf einem Gerät aber noch nicht
bestätigt. Die großen Dateien stimmen mit Mias `scripts/config.sh` überein (`model-00001-of-00001.safetensors`
`65e60f51…`, `mtp.safetensors` `7c3b6513…`).

## Engine und Abbild

| Teil | Quelle | Stand |
|---|---|---|
| Rezept von MiaAI-Lab (Bauweg, Patches 0001 bis 0050) | https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold | Commit `3c1c460cc9e0d1aeee97060f99c76ea45c8de92d`, Apache-2.0 |
| TensorFold (Zig-Engine, PR #4441 „C4“) | https://github.com/jschmied/TensorFold | Commit `dc2ca8a1785df6ee5c8489ee7cd18e29cf7b4568`, Apache-2.0, ältere Teile MIT |
| Patches-Hash (`image_hash` aus Mias `scripts/config.sh`) | über alle 50 Patches, das Dockerfile und die Bauparameter | `1cc8894236e5` |
| Basisabbild | `nvcr.io/nvidia/pytorch:26.07-py3` | Digest `sha256:2140e699b3beaf7f96a0081fd9c9406bc3832b435cdb60dfa2d261f7d2f34a1c` |
| Gemessenes Abbild | gebaut am 03.12.2026 mit Mias `scripts/prepare.sh`, 11,3 GB, nicht öffentlich; in `rezept.json` unter `registry.nextgen-systemhaus.de/lai/tensorfold-inkling2` mit demselben Digest, weil die Engine-Vorlage nur diesen Namen erlaubt | Digest `sha256:3e4a283c88ae97df0146eef2cc71decf862a8c37961a2202d029712215ac67af` |
| Engine-Vorlage für LAI | `tensorfold` 2026.12.1 aus dem LAI-Repo (`schemas/beispiele/engine-vorlagen/vorlagen/tensorfold.json`) | SHA-256 (kanonisch, ohne Signatur) `8ff65d3bef2c5f795c6d5c2861ed6e19803f3e04eb952530b78265550f42d00b` |

## Startskripte

`start.sh` und `stop.sh` hat das nextgen Lab geschrieben (Apache-2.0). Ablauf und Prüfungen folgen Mias `start.sh`,
`scripts/config.sh` und `scripts/prepare.sh` am Commit `3c1c460` (Apache-2.0, Copyright MiaAI-Lab): Bau über
`scripts/prepare.sh` und dessen Patches-Hash, Prüfung des Labels `tf.patches`, die Variablen `TF_INKLING2_*`,
`TF_REASONING_FIELD` und `TENSORFOLD_MEMORY_RESERVE_GIB`, die Hilfeausgabe aus dem Kopfkommentar. Anders als bei Mia
läuft der Container nicht mit `--network host` und `--ipc=host`, sondern im Schutzrahmen des LAI-Helfers (internes
Netz, kein root, `--cap-drop ALL`, `no-new-privileges`, schreibgeschützt bis auf `/work`, `--shm-size 2g`).

Startparameter und Umgebung stammen aus dem Messlauf vom 03.12.2026 (LAI, `docs/auftraege/opus/agy/PLAN-REZEPTE.md`,
Abschnitt „Messlauf TensorFold/Inkling“).

## Messlauf

Noch keiner. Speicherwerte in `rezept.json` von `chat-inkling-2-mini` übernommen.
