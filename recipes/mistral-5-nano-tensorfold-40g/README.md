# Mistral 5 NemoChonk Nano (95B-A7B · 40 GiB Compact H3-512)

Kompaktes Co-Hosting ohne Experten-Pruning (512/512 Experten in 3-Bit H3-PRMT, 0 B Extra-Disk): 45,1 GiB Peak-RAM (76,5 GiB frei!), 58,11 tok/s c=1 (Peak 67,07), 114,8 tok/s c=4, 163,9 tok/s c=8, 1074 tok/s 4k-Prefill & 4/5 Coding-Suites (19/19 Unit-Tests).

## Starten (NVIDIA DGX Spark `GB10`, `sm_121a`, Zero-Python)
```bash
DRY_RUN=1 ./start.sh                                 # Docker-Befehl prüfen
LIZENZ_ANGENOMMEN=mistral-5-open-weight-2026 ./start.sh  # laden, bauen & starten
./stop.sh                                            # sauber anhalten
```

Engine: [`lailab-laihub/TensorFold@b05249c9`](https://github.com/lailab-laihub/TensorFold/commit/b05249c925fccc1cca76031f7902e8f22b66b83a) · Modell: [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/734979ee6f2e51b194a223139ce58b00f7a6dde2)
