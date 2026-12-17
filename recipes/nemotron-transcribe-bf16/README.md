# NVIDIA Nemotron 3.5 Transcribe 30B-A4B — BF16 Lossless (TensorFold)

Verlustfreie **BF16-Original-Edition** für den **DGX Spark (GB10, `aarch64`, `sm_121`)**: Audio-Encoder, Backbone und `lm_head` bleiben zu **100 % unverändert in BF16** (`0/19` Zeichen-Abweichungen gegenüber dem unbearbeiteten BF16-Checkpoint inklusive deutscher Ziffern-ITN wie *„15. Dezember 2026“* und *„42,5 %“*), während ausschließlich die MoE-Experten des separaten MTP-Draft-Moduls on-the-fly in 4-Bit geladen werden (`MTP_4BIT=1`).

## Starten

```sh
LIZENZ_ANGENOMMEN=openmdw-1.1 ./start.sh
```

Optionale Umgebungsvariablen:
- `MTP_4BIT=1` *(Vorgabe)* komprimiert nur den separaten MTP-Drafter (`+20,7 %` DE/EN, `+39,5 %` 5-Sprachen-Korpus, bitgenaue Target-Verifikation); `MTP_4BIT=0` hält auch den Drafter in BF16.
- `HEAD_FP8=0` *(Vorgabe)* hält den `lm_head` verlustfrei in BF16; `HEAD_FP8=1` steigert den Durchsatz weiter (`15,27×` / `20,40×`), sparte im Messlauf bei identischen `0/19` Zeichen Diffs.
- `DRAFT_COVERAGE=1` *(Vorgabe)* schaltet bei mehrsprachigen Token (Umlaute/ß/Ziffern) automatisch auf das volle Vokabular um.
- `DRY_RUN=1 ./start.sh` zeigt den gehärteten `docker run`-Aufruf ohne Start.

Vollständige Messwerte: [`../../berichte/nemotron-transcribe-dgx-spark-tensorfold.md`](../../berichte/nemotron-transcribe-dgx-spark-tensorfold.md).
