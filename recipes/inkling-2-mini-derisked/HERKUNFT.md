# Herkunft: chat-inkling-2-mini

## Modell

| Teil | Quelle | Stand |
|---|---|---|
| Modell | https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked | Revision `c352150aacc7d0ca4f6e4f4994cfe39b1077daa8`, Prüfliste `pruefsummen/modell.sha256`, SHA-256 der Liste `e1d1d6525a79d180214564537db155b90bb4f2a0c5f035d20c4e5da4f6e9cf3b` |
| Basis des Modells | https://huggingface.co/thinkingmachines/Inkling-2-Mini | abgeleitet von Blackfrost AI |
| Lizenz Modell | Modellkarte von Blackfrost: `license: other`, „Per the upstream Thinking Machines release terms“; die Karte von thinkingmachines/Inkling-2-Mini (Revision `7a67ae2`) nennt `license: apache-2.0` mit `license_link` auf https://www.apache.org/licenses/LICENSE-2.0; eine Lizenzdatei hat keine der beiden Revisionen | `lizenzen/LICENSE-2.0.txt`, am 15.12.2026 geholt von https://www.apache.org/licenses/LICENSE-2.0.txt (kein fester Stand), SHA-256 `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`, in `rezept.json` als `lizenz.text_sha256` nachgetragen (A947b). Die Model Acceptable Use Policy (https://thinkingmachines.ai/model-acceptable-use-policy/) gibt es nur als Webseite ohne festen Stand (zwei Abrufe, zwei Hashes); sie liegt nicht als Text bei und ist nicht Teil der Annahme (offen, Bericht A947b). |
| Drafter | https://huggingface.co/incoai/Inkling-2-Mini-DFlash2 | Revision `4f9088ea66c21f2b99ed657d1941c306b03e84d2`, Prüfliste `pruefsummen/drafter.sha256`, SHA-256 der Liste `e906253c5a1098656dbbcb3beb97a202b2144c986a4d83434494ec1d2bea7ed2` |

Die Prüfsummenlisten entstehen aus der Dateiliste der Revision (`https://huggingface.co/api/models/<repo>/revision/<rev>?blobs=true`):
LFS-Dateien mit dem SHA-256 aus der API, kleine Dateien geladen und gehasht, Punktnamen ausgelassen, nach Bytes
sortiert, Format von `sha256sum`. Der SHA-256 der Liste ist der Prüflisten-Hash, den LAI in `quellen[].sha256`
erwartet. Abgeglichen am 14.12.2026: Für dieses Modell ergibt die Liste denselben Hash wie das LAI-Rezept, das am 03.12.2026 auf dem Messgerät
geladen und geprüft wurde. Der Drafter-Hash ist so gerechnet, auf einem Gerät aber noch nicht bestätigt.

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

03.12.2026, NVIDIA DGX Spark (GB10), isoliert und nicht an LAI angebunden. Werte und Einstellungen: `messwerte.json`.
