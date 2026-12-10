# η: how much EEG is in an EEG foundation model?

Code for

> Jeet Bandhu Lahiri and Siddharth Panwar. *How much EEG is in an EEG foundation model? A first-principles measure of what pretraining learns.* Preprint, 2026.

η measures what self-supervised pretraining has put into an EEG representation. It runs on the **frozen pretrained encoder**, with no training and no labels at test time.

Each comparison uses three real windows from one patient in one state. X and A are independent; B has one clinical meaning changed by a controlled amount in natural units:
- the background state (a spectral morph toward the subject's own other state);
- an interictal epileptiform discharge (a real averaged IED at its natural SNR);
- the discharge's location (a reflection through the vertex).

η is the chance-corrected rate at which the model's geometry puts X nearer to A than to B, averaged over a ladder of change sizes. It is 0 for any map blind to the change and 1 when the change is always seen. A random-initialisation twin of each model isolates what pretraining added.

## Install

Tested with Python 3.12, PyTorch 2.15, braindecode 2.1.0 and MNE 1.13.

```bash
python3.12 -m venv .venv
```

```bash
.venv/bin/pip install numpy scipy scikit-learn matplotlib torch braindecode==2.1.0 mne huggingface_hub safetensors pyyaml pytest
```

```bash
.venv/bin/python -m pytest -q
```

Run every script from the repository root. Outputs go to `results/`.

## Data

All data are public; data and caches live under `~/eeg_data/` and `~/mne_data/`.

| Dataset | How to get it |
|---|---|
| vepiset (84 patients, CC BY; Figshare doi:10.6084/m9.figshare.28069568) | `python -I scripts/fetch_vepiset.py https://ndownloader.figshare.com/files/53623010 16917002806 ~/eeg_data/vepiset/MAT_Files` fetches only the 84 continuous recordings (11.4 GB) from the 16.9 GB archive, checking every CRC. |
| EEGMMIDB (PhysioNet) | Downloaded through MNE on first use. |
| LEMON (MPI Leipzig) | `python -I scripts/fetch_lemon.py ~/eeg_data/lemon_s3` fetches the preprocessed eyes-open/closed files. |
| TUSZ v2.0.3 | Licensed by the Neural Engineering Data Consortium; not redistributable. Copy `eegness/montage.py` next to `scripts/tusz_extract.py`, run `python -I tusz_extract.py <tusz_root>/v2.0.3/edf tusz_windows.npz` where the corpus is stored (numpy and scipy only), and put the output in `~/eeg_data/study2/`. |
| Model checkpoints | `python scripts/fetch_checkpoints.py` downloads them from the Hugging Face Hub and records the commit hashes. |

## Run

**Study 1.** The banks are built and cached on first use. Embedding all models, twins and references takes about 1.5 h on an Apple-silicon laptop:

```bash
.venv/bin/python scripts/embed_v3.py --refs --ieds
```

```bash
.venv/bin/python scripts/score_v3.py && .venv/bin/python scripts/analyse_v3.py
```

```bash
.venv/bin/python scripts/intervene_v3.py && .venv/bin/python scripts/spatial_readout_v3.py
```

**Robustness.**
- Extra twin seeds: run `scripts/embed_v3.py --arms ri0 --seeds 1 2 --ieds`, then `scripts/twin_seeds_v3.py`.
- Channel read-out for all three families: `scripts/spatial_readout_r2.py`.
- Noise sweep: `scripts/noise_theory_v3.py`.

**Study 2 (LEMON, new EEGMMIDB subjects):**

```bash
.venv/bin/python scripts/embed_s2.py --banks mmi2_state mmi2_nat lemon_state lemon_nat
```

```bash
.venv/bin/python scripts/score_s2.py
```

**TUSZ:**

```bash
.venv/bin/python scripts/embed_s2.py --banks tusz_nat && .venv/bin/python scripts/score_tusz.py
```

**Figures:**
- `scripts/fig1_method.py` writes the method figure to `results/figures/`.
- `scripts/fig_v3.py` writes the results figure to `results/eta_v3/`.
- `scripts/figS1_noise.py` writes the noise figure to `results/figures/`.

## Layout

The `eegness` package:

| File | Contents |
|---|---|
| `eta3.py` | The index: ABX triplets, control variate, family scores, thresholds, two-way cluster bootstrap. |
| `bank3.py` | The real-EEG banks: state morph, IED templates and insertion, reflection. |
| `refs3.py` | The eight reference feature sets. |
| `crit3.py` | The natural-window criteria. |
| `io3.py` | Embedding loading. |
| `ext2.py` | The external banks (LEMON, EEGMMIDB-new, TUSZ). |
| `vepiset.py`, `realeta.py` | Data loading (vepiset, EEGMMIDB). |
| `montage.py`, `operators.py`, `features.py`, `synth.py`, `metrics.py` | Montage geometry, signal operators, reference features, background RMS, linear probe. |
| `encoders/fm.py` | The 15 foundation models and their random-initialisation twins. |
| `encoders/baselines.py`, `encoders/base.py` | The random convolutional reference and the encoder interface. |

Other folders:
- `scripts/`: the pipeline above, with shared statistics in `stats_util.py`.
- `configs/roster.yaml`: the model roster.
- `benchmarks/`: published benchmark numbers, used descriptively only, with sources.

## Citation

```bibtex
@misc{lahiri2026eegness,
  author = {Lahiri, Jeet Bandhu and Panwar, Siddharth},
  title  = {How much {EEG} is in an {EEG} foundation model? A first-principles measure of what pretraining learns},
  year   = {2026},
  note   = {Preprint}
}
```

## License

MIT (see `LICENSE`). The datasets keep their own licences.
