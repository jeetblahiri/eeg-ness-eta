# Benchmark numbers used as external criteria (not re-run by us)

| File | Source | Version read | How obtained |
|---|---|---|---|
| `eegfmbench_v3.csv` | Xiong et al., *EEG-FM-Bench*, arXiv:2508.17742 (ICML 2026) | v3, 15 Jun 2026 | Parsed from the PDF text of Appendix Tables 2-6 and 9 (`pdftotext -layout`); spot-checked against the printed tables. Protocols: `full_single` (T2), `full_multi` (T3, main), `frozen_multi` (T4), `lora_multi` (T5), `scratch_full_multi` (T6, random init), Mantis/Moment (T9). 5 seeds, mean±std. |
| `adabrain_v2.csv` | *AdaBrain-Bench*, arXiv:2507.09882 | v2, 05 Aug 2025 | Transcribed from the HTML Tables 2-4. Foundation-model columns only. Table 3 EEGPT is linear probing per the text. No std reported. |

Caveats:
- EEG-FM-Bench marks pre-training/benchmark overlap with † (LaBraM-SEED; EEGPT-SEED, PhysioMI) and excludes those pairs from its own averages; `bench_criteria.py` does the same.
- AdaBrain-Bench Table 4 column alignment (few-shot ratios) was inferred from the extraction; only the cross-subject TS and the average are used.
