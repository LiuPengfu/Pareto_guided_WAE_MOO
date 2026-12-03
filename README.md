# Pareto-guided WAE Multi-objective Optimization

Multi-objective alloy design using a hierarchical Wasserstein autoencoder
(WAE) and latent-space NSGA-II optimization. The model learns alloy compositions,
processing conditions, and two properties: hysteresis and enthalpy. Optimization
starts around the encoded measured Pareto samples and minimizes both properties.

## Repository Contents

| File | Purpose |
| --- | --- |
| `WAE_reg_hier.py` | Train the WAE and save checkpoints, scalers, and loss history |
| `NSGLatent.py` | Run individual latent-space NSGA-II searches around Pareto centers |
| `wae_model.py` | Encoder, hierarchical decoder, property predictor, and loss functions |
| `nsga_core.py` | NSGA-II search, feasibility checks, and optimization metrics |
| `data_utils.py` | Data loading, paths, random seeds, and output directory handling |
| `pareto_utils.py` | Composition constraints, rounding, and hypervolume calculations |
| `training_data.xlsx` | Merged training dataset |
| `requirements.txt` | Python dependencies |

All six Python files and the workbook must remain in the same directory.
The training and optimization workflow does not require files from the original
development project.

## Installation

From the repository directory, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

The scripts use CPU execution. The checkpoint loader uses PyTorch's
`weights_only=True` option.

## Training Data

The input workbook is `training_data.xlsx`, with a worksheet named
`training_data`. It contains 251 samples merged in this order:

| Source | Included Samples | Selection |
| --- | ---: | --- |
| `DSC-DATA-0613_less9.xlsx` | 194 | From 202 rows, retain `5 < hysteresis < 100` and `enthalpy < -3` |
| `data_lit_less9_TNCV.xlsx` | 30 | Retain all rows |
| `data_exp_TiNiCuHfCo.xlsx` | 27 | Retain all rows |

The merged workbook preserves the source values and row order. No deduplication,
imputation, or unit conversion was applied when merging.

Inputs:

```text
Ti, Ni, Cu, Hf, Co, Zr, Pd, V, CR, Atemp, Atime
```

Targets:

```text
hysteresis, enthalpy
```

Element compositions are stored as percentages and divided by 100 before model
input. Process parameters and targets are standardized separately using
`StandardScaler`. The `source_file` and `source_excel_row` columns provide
provenance and are excluded from model inputs.

Both entry points read the merged worksheet directly without further filtering
or concatenation. The original `data_lit_less9_TNCH.xlsx` and
`better_sample_less.xlsx` files are excluded because they were not included in
the original training concatenation.

## Training

Run from the repository directory:

```bash
python WAE_reg_hier.py
```

Default settings:

| Parameter | Value |
| --- | --- |
| Epochs | 3000 |
| Batch size | 32 |
| Learning rate | 0.001 |
| Random seed | 1 |
| Latent dimensions | 4 |
| Hidden dimensions | 400 |
| Reconstruction-only warmup | 500 epochs |
| Checkpoint interval after warmup | 50 epochs |

The active loss is:

```text
reconstruction = 1.2 * element_BCE + 5.0 * process_MSE
total = reconstruction + 0.1 * MMD
```

After the first 500 epochs, training adds `1.5 * property_MSE`.
Contrastive loss is not used.

Outputs are saved to `outputs/models/`:

- Periodic `wae_model_hierarchical_epoch_<index>.pth` checkpoints.
- `wae_model_hierarchical_final.pth`, updated after every epoch.
- `scaler_process_hierarchical.pkl` and `scaler_y_hierarchical.pkl`.
- `training_history.csv`, containing per-epoch loss components.
- `model_config.json`, containing parameters and the input workbook fingerprint.

Checkpoint names use zero-based epoch indices. For example, `epoch_1400`
represents 1401 completed training epochs. Periodic checkpoints begin at index
500 and are saved every 50 epochs thereafter.

Use `--data` and `--output-dir` to select another workbook or output directory.
Output directories must be empty to prevent overwriting previous runs.
Default paths are resolved relative to the scripts rather than the working
directory.

## Optimization

After training, run:

```bash
python NSGLatent.py
```

By default, optimization loads
`outputs/models/wae_model_hierarchical_epoch_1400.pth` and the matching scalers.
To use the final checkpoint instead:

```bash
python NSGLatent.py --checkpoint wae_model_hierarchical_final.pth
```

To select another model directory:

```bash
python NSGLatent.py --model-dir path/to/models
```

Default search settings:

| Parameter | Value |
| --- | --- |
| Random seed | 10 |
| Generations | 10 |
| Population per center | 30 |
| Local latent range | 0.1 |
| Mutation rate | 0.1 |
| Effective crossover rate | 0.9 |
| Initial Pareto fronts used as centers | 1 |

The effective crossover rate is the optimizer constructor's default of 0.9.
The legacy `NSGA_CROSSOVER_RATE = 0.8` constant is not passed to the constructor.

The decoder constrains the Ti+Hf+Zr total fraction to 0.45-0.55 during training
and 0.49-0.51 during optimization, preserving the original workflow.
Element and property bounds are defined in `nsga_core.py`.
Search feasibility checks use unrounded values. Final filtering applies
composition and property rounding, composition-sum checks, and a heat-treatment
temperature limit of `Atemp < 1773`.

Generated compositions are rounded to 0.1 percentage points and predicted
properties to one decimal place. Measured initial properties remain unchanged.
The accepted rounded composition total is 99.9%-100.1%.
Hypervolume improvement is calculated against the measured initial labels,
using the fixed reference point `(100.0, 5.0)` for both minimization objectives.

Results are saved to `outputs/optimization/`:

| Output | Contents |
| --- | --- |
| `optimized_all_compositions.csv` | All final feasible candidates with compositions, processes, and predictions |
| `optimized_pareto_front.csv` | Optimized Pareto candidates, deduplicated by rounded composition |
| `optimized_better_than_initial.csv` | Candidates that dominate at least one initial Pareto point and are not dominated by any initial Pareto point |
| `optimized_latent.npy` | Final feasible latent vectors |
| `optimized_objectives.npy` | Corresponding predicted objectives |
| `individual_nsga_results.npy` | Per-center populations, histories, and search summaries |
| `optimization_summary.csv` | Per-center summary statistics before final feasibility filtering |
| `optimization_metrics.csv` | Validity, uniqueness, novelty, diversity, and HV/HVI metrics |
| `optimization_config.json` | Run parameters, constraints, and model/data fingerprints |

Optimization checks the workbook fingerprint when the model configuration is
available. Use the same workbook that was used for training; changing workbook
formatting also changes its file fingerprint.

## Verification

The extracted workflow was compared with the original implementation:

- All 3263 numeric input and target values and their row order matched exactly.
- A three-epoch training comparison with a one-epoch warmup produced identical
  model weights and total losses across the loss-schedule transition.
- Using the original epoch-1400 checkpoint, searches over all 14 measured Pareto
  centers with a population of four and two generations produced identical
  centers, final populations, objectives, and filtered results.

These checks cover short runs. A complete default 3000-epoch training run was
not performed as part of the extraction checks.
