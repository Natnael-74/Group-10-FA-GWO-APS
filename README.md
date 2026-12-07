# Group-10-FA-GWO-APS

## Folder structure

```text
Group-10-FA-GWO-APS/
├── configs/
├── data/
│   ├── raw/
│   ├── metadata/
│   ├── processed/
│   ├── splits/
│   └── factual_instances/
├── models/
│   ├── adult/
│   ├── german_credit/
│   └── loan_scm/
├── src/
│   ├── algorithms/
│   ├── ablation/
│   ├── baselines/
│   ├── preprocessing/
│   ├── evaluation/
│   └── utils/
├── experiments/
├── results/
│   ├── main/
│   ├── ablation/
│   ├── supplementary/
│   ├── tables/
│   ├── figures/
│   ├── evidence/
│   └── metric-denominators.csv
├── docs/
│   ├── experimental-protocol.md
│   └── licenses/
├── requirements.txt
├── reproduce.sh
└── README.md
```

## Commands

Run from the repository root in a Bash shell.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

| Command | Action |
| --- | --- |
| `./reproduce.sh setup` | Set up the pinned baseline implementations. |
| `./reproduce.sh verify` | Check the packaged data, models and archived trial files. |
| `./reproduce.sh full --plan` | Show the reproduction workload. |
| `./reproduce.sh full --sample` | Run a small preview under `reproduced/full/`. |
| `./reproduce.sh full` | Refit the classifiers, rerun the archived trials and replace the verified files in `results/` using the original filenames and CSV column order. |
| `./reproduce.sh train` | Refit the six classifiers under `models/refit/`. |
| `./reproduce.sh main --dataset adult --classifier lr --algorithm fa-gwo-aps --seed 1` | Run one comparison block under `reproduced/results/main/`. |
| `./reproduce.sh main --dataset german_credit --classifier lr --algorithm aps --seed 1` | Run one ablation block under `reproduced/results/ablation/`. |
| `./reproduce.sh tables` | Rebuild the comparison tables. |
| `./reproduce.sh figures` | Rebuild PNG and SVG figures. |
| `./reproduce.sh report` | Rebuild both tables and figures. |
