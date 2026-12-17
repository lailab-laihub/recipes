# NVIDIA Nemotron 3.5 Transcribe 30B-A4B (TensorFold)

Reproduzierbares Rezept für den **DGX Spark (GB10, `aarch64`, `sm_121`)** mit nativer **TensorFold-Engine** (`zig`/`cuda`) und einem **dünnen Dual-Protokoll-Gateway** (`gateway/server.py` + `ffmpeg`).

## Prinzip: Reine Engine + schlankes Dual-Protokoll-Gateway

1. **Schicht 1 – `tensorfold-native` (`127.0.0.1:8199`):** Hält den Audio-Encoder (`nemo_audio`), Backbone und MTP-Drafter kompakt und schnell – ohne OpenAI-Multipart-Parser oder Transcoding-Code in den C/Zig-Kernelpfad zu ziehen.
2. **Schicht 2 – `gateway/server.py` (`0.0.0.0:8000`):** Bietet nach außen **beide Standards** auf demselben Port an:
   - **`POST /v1/audio/transcriptions`** (OpenAI-Whisper-kompatibel: `multipart/form-data`, beliebige Audio-/Videoformate wie MP3, Opus, M4A, FLAC, WebM oder WAV, automatisch per `ffmpeg` in 16 kHz Mono PCM16 WAV gewandelt).
   - **`POST /v1/chat/completions`** (kompatibel mit **LAI `nemotron-audio`** und NVIDIA vLLM: 16-kHz-Mono-WAV geht **Zero-Copy** durch; andere Formate in `audio_url` werden transparent per `ffmpeg` gewandelt).

> Hinweis zu Wort-Timestamps (`ctc_timestamps`): TensorFold fokussiert auf maximale Transkriptionsgeschwindigkeit und lädt `model-ctc-bf16.safetensors` nicht. Falls `lai-betrieb` Absatzzeiten benötigt, kann am Gateway `zeitmarken: false` genutzt oder künftig eine leichte Alignment-Stufe ergänzt werden.

## Starten

```sh
LIZENZ_ANGENOMMEN=openmdw-1.1 ./start.sh
```

Optionale Umgebungsvariablen:
- `HEAD_FP8=1` *(Vorgabe)* nutzt einen in `F8_E4M3` gepackten `lm_head`/`draft_head` (`−0,45 GiB` VRAM, höchste Geschwindigkeit); `HEAD_FP8=0` lädt den unveränderten BF16-Head.
- `DRAFT_COVERAGE=1` *(Vorgabe)* schaltet bei nicht vom Subset abgedeckten Sprachen (z. B. Deutsch) automatisch auf den vollständigen Head um.
- `DRY_RUN=1 ./start.sh` zeigt den gehärteten `docker run`-Aufruf ohne Start.

Details und vollständige Messwerte (BF16 Lossless vs. NVFP4 vs. vLLM über 5 Sprachen): [`../../berichte/nemotron-transcribe-dgx-spark-tensorfold.md`](../../berichte/nemotron-transcribe-dgx-spark-tensorfold.md).
