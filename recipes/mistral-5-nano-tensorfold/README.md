# Mistral 5 NemoChonk Nano (95B-A7B · TensorFold CUDA Lossless)

100 % bit-exakt verlustfreie Zero-Python Zig/CUDA-Engine (Wave-6): 63,96 tok/s c=1 Median (Peak 69,79 · Code-Refactor-Copy 108,0 tok/s!), 105–115 tok/s c=4, 147–166 tok/s c=8, 1079 tok/s 4k-Prefill (Warm-Prefix-Cache 42,6 ms = 105,3×!), 60,8 GiB Peak-RAM (60,8 GiB frei!).

## Starten (NVIDIA DGX Spark `GB10`, `sm_121a`, Zero-Python)
```bash
DRY_RUN=1 ./start.sh                                 # Docker-Befehl prüfen
LIZENZ_ANGENOMMEN=mistral-5-open-weight-2026 ./start.sh  # laden, bauen & starten
./stop.sh                                            # sauber anhalten
```

Engine: [`lailab-laihub/TensorFold@b05249c9`](https://github.com/lailab-laihub/TensorFold/commit/b05249c925fccc1cca76031f7902e8f22b66b83a) · Modell: [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/734979ee6f2e51b194a223139ce58b00f7a6dde2)
