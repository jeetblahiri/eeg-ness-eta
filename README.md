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

All data are public. Data and caches live under `~/eeg_data/` (set `EEGNESS_DATA` to use another folder) and `~/mne_data/`.

| Dataset | How to get it |
|---|---|
| vepiset (84 patients, CC BY; Figshare doi:10.6084/m9.figshare.28069568) | `python -I scripts/fetch_vepiset.py https://ndownloader.figshare.com/files/53623010 16917002806 ~/eeg_data/vepiset/MAT_Files` fetches only the 84 continuous recordings (11.4 GB) from the 16.9 GB archive, checking every CRC. |
| EEGMMIDB (PhysioNet) | Downloaded through MNE on first use. |
| LEMON (MPI Leipzig) | `python -I scripts/fetch_lemon.py ~/eeg_data/lemon_s3` fetches the preprocessed eyes-open/closed files. |
| TUSZ v2.0.3 | Licensed by the Neural Engineering Data Consortium; not redistributable. Copy `eegness/montage.py` next to `scripts/tusz_extract.py`, run `python -I tusz_extract.py <tusz_root>/v2.0.3/edf tusz_windows.npz` where the corpus is stored (numpy and scipy only), and put the output in `~/eeg_data/study2/`. |
| Model checkpoints | `python scripts/fetch_checkpoints.py` downloads them from the Hugging Face Hub and records the commit hashes. |

## Score your own model

`score_encoder` takes a frozen encoder and returns η, the three family scores, δ75 per family and 95% bootstrap CIs. It needs only vepiset and EEGMMIDB: the first call builds the banks from them and caches them in `~/eeg_data/eta_banks`. Run from the repository root:

```python
import numpy as np
from eegness import score_encoder

def log_power(x):                           # x: [batch, 19, 2000], µV at 200 Hz
    return np.log(x.var(axis=-1) + 1e-6)    # -> [batch, 19]

result = score_encoder(log_power)
print(result)                               # result.eta, .families, .delta75, .ci
```

The encoder gets 10-s windows of the 19 10-20 channels in the order of `eegness.montage.CH_NAMES_1020`, common-average referenced. A plain function like the one above is enough for fixed features. For a network, pass any object with `encode(x, ch_names, fs)` that returns `{"mean": embeddings}` (see `eegness/encoders/base.py`), and do your model's own resampling, scaling and channel mapping inside it, as `eegness/encoders/fm.py` does for the 15 models in the paper. With the default settings the bootstrap draws are the paper's, so your CIs are paired with its numbers.

From the command line, `scripts/score_model.py` scores a model from the paper by name or Hugging Face id, or your own code as `module:callable`. It prints the same numbers and, when the architecture can be re-initialised, the random-initialisation twin's η and Δη with a paired CI:

```bash
.venv/bin/python scripts/score_model.py braindecode/labram-pretrained
```

For your own encoder, give it a `random_init(seed)` method that returns the twin, or let the script reset every torch module with `reset_parameters()`.

## Run

**Study 1.** The banks are built and cached on first use. Embedding all models, twins and references takes about 1.5 h on an Apple-silicon laptop:

```bash
.venv/bin/python scripts/embed.py --refs --ieds
```

```bash
.venv/bin/python scripts/score.py && .venv/bin/python scripts/analyse.py
```

```bash
.venv/bin/python scripts/intervene.py && .venv/bin/python scripts/spatial_readout.py
```

**Robustness.**
- Extra twin seeds: run `scripts/embed.py --arms ri0 --seeds 1 2 --ieds`, then `scripts/twin_seeds.py`.
- Channel read-out for all three families: `scripts/spatial_readout_all.py`.
- Noise sweep: `scripts/noise_theory.py`.

**Study 2 (LEMON, new EEGMMIDB subjects):**

```bash
.venv/bin/python scripts/embed_study2.py --banks mmi2_state mmi2_nat lemon_state lemon_nat
```

```bash
.venv/bin/python scripts/score_study2.py
```

**TUSZ:**

```bash
.venv/bin/python scripts/embed_study2.py --banks tusz_nat && .venv/bin/python scripts/score_tusz.py
```

**Figures:**
- `scripts/fig1_method.py` writes the method figure to `results/figures/`.
- `scripts/fig_results.py` writes the results figure to `results/eta/`.
- `scripts/figS1_noise.py` writes the noise figure to `results/figures/`.

## Layout

The `eegness` package:

| File | Contents |
|---|---|
| `abx.py` | The index: ABX triplets, control variate, family scores, thresholds, two-way cluster bootstrap. |
| `abxbanks.py` | The real-EEG banks: state morph, IED templates and insertion, reflection. |
| `scoring.py` | `score_encoder`: η of any encoder in one call. |
| `references.py` | The eight reference feature sets. |
| `natural_criteria.py` | The natural-window criteria. |
| `embeddings.py` | Embedding loading. |
| `external.py` | The external banks (LEMON, EEGMMIDB-new, TUSZ). |
| `vepiset.py`, `eegmmidb.py` | Data loading (vepiset, EEGMMIDB). |
| `montage.py`, `operators.py`, `features.py`, `snr.py`, `metrics.py` | Montage geometry, signal operators, reference features, background RMS, linear probe. |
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
