# Mistral 5 NemoChonk Nano (95B-A7B · TensorFold CUDA MXFP8-Full)

On-the-fly MXFP8-Full + Wave-6 (0 B Extra-Disk): 66,82 tok/s c=1 Median (Peak 79,84 auf JSON & 79,72 auf Math!), 125,8 tok/s c=4, 179,5 tok/s c=8, 1081 tok/s 4k-Prefill, 59,2 GiB Peak-RAM (62,4 GiB frei!), 6/6 Fair-Bench PASS.

## Starten (NVIDIA DGX Spark `GB10`, `sm_121a`, Zero-Python)
```bash
DRY_RUN=1 ./start.sh                                 # Docker-Befehl prüfen
LIZENZ_ANGENOMMEN=mistral-5-open-weight-2026 ./start.sh  # laden, bauen & starten
./stop.sh                                            # sauber anhalten
```

Engine: [`lailab-laihub/TensorFold@b05249c9`](https://github.com/lailab-laihub/TensorFold/commit/b05249c925fccc1cca76031f7902e8f22b66b83a) · Modell: [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/734979ee6f2e51b194a223139ce58b00f7a6dde2)
