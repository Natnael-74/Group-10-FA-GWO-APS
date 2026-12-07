# Group 10 · FA-GWO-APS

This repository evaluates Feasibility-Aware Grey Wolf Optimization with Adaptive Pattern Search for tabular counterfactual recourse. The comparison uses FA-GWO-APS, DiCE–Genetic, NICE (sparsity) and MCCE with frozen logistic regression and multilayer perceptron pipelines. A counterfactual must reach favorable-class probability 0.5. Actionable success additionally requires an admissible output, including causal replay for Loan SCM.

## Results available in this snapshot

The checkpoint cutoff was 7 December 2026 at 11:00:41 Addis Ababa time. Each classifier uses the same reserved factuals. Each cell in the main tables uses the complete matched seeds shown below. The inventory also retains every completed partial block captured at the cutoff.

| Dataset | Held-out people | Stochastic seeds in main tables | Main trial records archived | Main attempts used in tables, both classifiers |
| --- | ---: | --- | ---: | ---: |
| Adult | 40 | 1–10 | 2,480 | 2,480 |
| South German Credit | 36 | 1–10 | 2,232 | 2,232 |
| Semi-Synthetic Loan SCM | 40 | 1–27 | 6,700 | 6,560 |

NICE contributes one main result per person and classifier. The archive also contains 380 Loan diversity, 233 stability and 372 ablation trial records. All three datasets have complete ablation seeds 1–5. Loan SCM also has 12 LR ablation trials for seed 6. Adult and South German Credit have outstanding supplementary measurements. The generations and timings in the archive are original observations. The two classifier tables report the 18 metrics with their applicable denominators. [Logistic Regression (LR)](results/tables/logistic-regression.csv) · [Multilayer Perceptron (MLP)](results/tables/multilayer-perceptron.csv) · [Denominators and availability](results/metric-denominators.csv)

## Run locally

The packaged data, models and trial CSVs are sufficient to regenerate the tables and plots offline. Run these commands from the repository root in a Python environment with the pinned scientific packages. The original environment used Python 3.13.5. For a fresh environment, use `python -m pip install -r requirements.txt`. Set `PYTHON_BIN` to select a particular interpreter.

```bash
./reproduce.sh verify
./reproduce.sh tables
./reproduce.sh figures
```

The first command checks the frozen input hashes, model predictions, split membership and trial files. The second recreates the eleven tables. The last command creates fourteen figures in both editable SVG and 600 DPI PNG format in `results/figures/`. The generated figures are available in [results/figures/](results/figures/). `./reproduce.sh report` builds both the tables and figures.

The four-method figure `query-progress-and-seed-variability.svg` uses matched main trials. Each step records the first delivered actionable output; failures stay in the denominator. The lower panels show seed means for changed-feature count and Gower distance among actionable outputs. NICE contributes one deterministic value per dataset and classifier. The separate FA-GWO-APS convergence and fitness figures use its recorded lexicographic incumbents.

## Reproduce the fitted classifiers

`./reproduce.sh train` fits the six selected scikit-learn classifiers from the packaged raw records. To refit one, use the dataset and classifier options.

```bash
./reproduce.sh train
./reproduce.sh train --dataset german_credit --classifier mlp
```

The six pipelines shipped in `models/<dataset>/<classifier>/model.joblib` are the previously trained models used to generate the archived results. This command reproduces their final training procedure. Each fit uses the full settings in `models/<dataset>/<classifier>/configuration.json`, seed 42 and a single numerical-library thread. The runner checks the raw-data and split hashes, clones the preprocessing specification and fits both preprocessing and classifier on training plus validation rows in the archived order. Test rows enter only after fitting. The original model searches and nested evaluation estimates are archived separately.

The standalone training command writes a fresh `model.joblib` and an `evaluation.json` under `models/refit/<dataset>/<classifier>/`. The report records the fit and test counts, iterations, six held-out scores, confusion matrix, file checksums and prediction agreement. The runner reloads the fresh pipeline and checks all held-out probabilities against the frozen pipeline when present. It also checks independently archived factual probabilities. The checks require absolute error at most `1e-10` and identical decisions at threshold 0.5. A separate flag records byte-for-byte identity. Single-seed runs and sample previews use the shipped pipelines. A full reproduction uses its own refitted pipelines. The published predictive table retains its original evaluation protocol.

## Full counterfactual reproduction

`./reproduce.sh full` reruns the exact factual IDs, classifiers, methods, conditions and seeds listed in the packaged trial CSVs. This includes recorded failures and partial seed files. It first refits all six pipelines from the selected configurations, verifies their held-out predictions against the shipped models, and uses the refits for counterfactual generation. Each full run keeps its pipelines and held-out evaluation reports in `models/refit/full/<run>/<dataset>/<classifier>/` and reuses its verified fits when resumed. The paper tables retain the archived model-selection, nested evaluation and sensitivity evidence. Stability uses main results from the same reproduction. The default and highest allowed seed is **30**. A seed enters the run only if the snapshot contains its trial IDs. NICE runs once per factual, classifier and condition at seed 1.

```bash
./reproduce.sh full --plan
./reproduce.sh full --sample
./reproduce.sh full
```

`--plan` previews both stages without fitting or generating trials. `--sample` runs a few seed-1 factuals, including one German Credit ablation, one FA-GWO-APS trial and matched NICE stability, and saves a preview under `reproduced/full/`. Run the same command to resume after an interruption. `--max-seed N` accepts 1 through 30 inclusive. A lower cap produces a separate preview with its own reports. Only the default full scope publishes to `results/`.

Run `./reproduce.sh full` from your local checkout to replace the published results there. For example, the regenerated `results/ablation/adult-lr-fixed-seed-01.csv` replaces the file at that exact path after verification. Runtime and other measured values can change between machines.

The runner checkpoints each factual and preserves the original CSV filenames, columns and column order. Once the complete run passes verification, it rebuilds the eleven tables, metric denominators and fourteen figures in both formats from the fresh trials and publishes the result tree under `results/`. The prior tree stays in the printed `previous-results/` backup. If publication is interrupted, repeat `./reproduce.sh full` to finish it. Generation and publication require a POSIX environment and enough storage for both trees.

## Reproduce a generation run

On a fresh clone run `./reproduce.sh setup` to install the pinned official baseline sources. The desktop copy includes the prepared dependency cache. FA-GWO-APS and the reporting scripts use only the scientific requirements.

```bash
./reproduce.sh main --dataset adult --classifier lr --algorithm fa-gwo-aps --seed 1
./reproduce.sh main --dataset loan_scm --classifier mlp --algorithm nice --seed 1
```

The first command writes `reproduced/results/main/adult-lr-fa-gwo-aps-seed-01.csv`. Each row identifies one held-out factual and its outcome, including failures. Each completed row is saved immediately. Repeating a command resumes the same file. Use separate seed files for concurrent jobs.

When `--seed` is omitted, a single stochastic run uses seed 30 and NICE uses seed 1.

Use dataset IDs `adult`, `german_credit` and `loan_scm`, classifiers `lr` and `mlp`, and methods `fa-gwo-aps`, `dice-genetic`, `nice` and `mcce`. Add `--instance ID` for one factual. Use `--condition diversity` or `--condition stability` for the ten-person supplementary cohorts. Stability uses the matching main output. For three-person matched ablations, use `--algorithm fixed`, `aps`, `random` or `no-prune`. The full control is the corresponding FA-GWO-APS main row for the same person, classifier and seed.

## Repository layout

| Directory | Contents |
| --- | --- |
| `configs/` | Executed settings, frozen input hashes and experimental cohort sizes |
| `data/` | Raw records, per-dataset metadata, processed data, split memberships and selected factuals |
| `models/` | Six fitted scikit-learn pipelines, parameter JSON files and checksums |
| `src/` | FA-GWO-APS, baseline adapters, ablation definitions, preprocessing, common evaluation and query accounting |
| `experiments/` | Classifier refitting, generation, snapshot import, verification, table and figure entry points |
| `results/` | Per-seed main, ablation and supplementary CSVs, snapshot inventory, denominators and paper tables |
| `docs/` | Experiment design, data and implementation provenance, measurement limitations and upstream license |

The historical workers and W&B account are independent of this repository. Single-seed runs and previews write under `reproduced/`. A verified full run publishes under `results/`. A new snapshot can be imported into an empty destination with `python -m experiments.import_snapshot --help`. [Experimental protocol and interpretation](docs/experimental-protocol.md)
