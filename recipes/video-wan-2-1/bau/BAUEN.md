# Abbild für ComfyUI auf dem Gerät bauen

Comfy Org veröffentlicht kein eigenes Container-Abbild von ComfyUI. Deshalb baut `start.sh` das Abbild beim ersten
Start selbst. Die Schritte hier sind dieselben, falls Sie von Hand bauen. Die Rezepte `bild-flux-schnell` und
`video-wan-2-1` nutzen denselben Bau: Die Dateien in `bau/` sind in beiden Ordnern gleich und ergeben dasselbe Abbild
`lab-comfyui:96489a7-cu130`.

## Quelle

| Teil | Stand |
|---|---|
| ComfyUI | https://github.com/Comfy-Org/ComfyUI, Tag `v0.48.0` = Commit `96489a738aa2b10cf8505d63348543d5d9e0595a` vom 09.12.2026 |
| Dockerfile | `bau/Dockerfile` (vom nextgen Lab, Apache-2.0); ComfyUI selbst bringt keins mit |
| Basis | `nvidia/cuda:13.0.3-base-ubuntu24.04`, Index `sha256:7c7413a56200486f71f181cad9310f6fd31b6bb21816ade15fc9c1e1e927a5c1` (arm64-Manifest `sha256:56d9d8183e2181a20be6b0d3801d1f056a0e75c17706df939ba207b126e1cb9c`) |
| Python | 3.12 aus Ubuntu 24.04 (`apt`, Version nicht festgeschrieben) |
| Pakete | `bau/anforderungen.txt`: 106 Pakete, jedes mit Version und SHA-256, aufgelöst für `aarch64-manylinux_2_28` und Python 3.12 |
| PyTorch | `torch==2.14.1+cu130`, `torchvision==0.29.1+cu130` von download.pytorch.org; Rad für aarch64: `sha256:6afc5e5944fb0bd927e08d32a11f71d19154001f1c81fa00a6ed81a217451795` |

ComfyUI verlangt laut README für NVIDIA-Karten PyTorch mit cu130 oder neuer. Der GB10 braucht CUDA 13 und Treiber 580
oder neuer.

`anforderungen.txt` entstand aus `bau/pyproject.toml` (die Liste aus `requirements.txt` von ComfyUI v0.48.0 plus
PyTorch aus dem Index cu130):

```sh
uv pip compile pyproject.toml --python-version 3.12 --python-platform aarch64-manylinux_2_28 \
  --generate-hashes --no-build --exclude-newer 2026-12-14T00:00:00Z -o anforderungen.txt
```

## Schritte

```sh
mkdir comfyui-bau && cd comfyui-bau
git init -q ComfyUI
git -C ComfyUI fetch --depth 1 https://github.com/Comfy-Org/ComfyUI.git 96489a738aa2b10cf8505d63348543d5d9e0595a
git -C ComfyUI checkout FETCH_HEAD
git -C ComfyUI rev-parse HEAD     # muss 96489a738aa2b10cf8505d63348543d5d9e0595a sein
cp <rezept>/bau/Dockerfile <rezept>/bau/anforderungen.txt .

docker pull nvidia/cuda@sha256:7c7413a56200486f71f181cad9310f6fd31b6bb21816ade15fc9c1e1e927a5c1
DOCKER_BUILDKIT=1 docker build --pull=false -t lab-comfyui:96489a7-cu130 .
docker image inspect -f '{{.Id}}' lab-comfyui:96489a7-cu130
```

Danach startet `ABBILD=<Abbild-ID> ./start.sh` genau dieses Abbild.

## Was offen ist

- **Nicht gebaut.** Das Lab hat diesen Bau noch auf keinem Gerät ausgeführt. Ob PyTorch 2.14.1 mit cu130 auf dem GB10
  (sm_121) rechnet und ob das Rad von PyAV für aarch64 H.264 schreiben kann, zeigt erst der Messlauf.
- **Digest.** `rezept.json` nennt bis dahin den Platzhalter `sha256:000…0`. Docker-Bauten sind nicht bitgleich
  wiederholbar; der Messlauf hält die Abbild-ID des gemessenen Baus fest. Ein eigener Bau bekommt eine andere ID.
- Die Pakete von Ubuntu (Python 3.12, `libgl1`, `libglib2.0-0`) sind signiert, aber nicht auf eine Version festgelegt.
