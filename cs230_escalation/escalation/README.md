# Efficiency Attacks on Adaptive Network-Traffic Classifiers (CS230)

*Author: Dinmukhamed Umbetzhan*

Final report: [`final/report/main.pdf`](final/report/main.pdf). Main result: with 10% extra
bytes and 50 ms of total delay on the sender's own packets, the constrained attack raises
the escalation rate of the cascade from 0.12 to 0.48 (mean over 10 capture-level splits)
without lowering the accuracy of the final label.

Code for the milestone and the final report. It trains a two-stage *cascade* traffic classifier
(light 1D-CNN + heavy dilated 1D-CNN) on VNAT, then attacks the cascade's
**escalation gate** with realizable padding/delay perturbations so that flows
are pushed onto the expensive heavy path — inflating compute cost without
changing the predicted label.

## Files
| file | what it does |
|------|--------------|
| `data.py`     | load VNAT HDF5, label by file name, build `N×3` packet-prefix tensors, **capture-level** train/val/test split, synthetic smoke data |
| `jmodels.py`  | light 1D-CNN and heavy dilated 1D-CNN (JAX); feature map applied inside the model so attacks differentiate through raw bytes/ms |
| `jtrain.py`   | Adam training, cascade threshold τ, cost (FLOPs), accuracy / macro-F1 |
| `jattacks.py` | constrained PGD (padding+delay), random pad+jitter baseline, unconstrained PGD upper bound |
| `jrun.py`     | milestone: end-to-end run for one split → `milestone/results/` |
| `report.py`   | milestone: writes LaTeX tables + budget-vs-cost figure from `results.json` |
| `milestone/`  | the milestone report; `main.tex` `\input`s `results/*.tex` so numbers drop in automatically |
| `final_experiments.py` | final: all experiments for one or more splits (attacks, baselines, padding/delay ablation, budget sweeps, black-box transfer, defense, light-model variants) → `final/results/seed*.json` |
| `final_report.py` | final: aggregates the per-split JSON files into the tables, figures and `summary.txt` in `final/report/results/` |
| `final/report/` | the final report (`main.tex`, `main.pdf`, `references.bib`) |
| `final/results/` | raw per-split results of the final experiments (`seed0.json` … `seed9.json`) |
| `final/ANALYSIS_NOTES.md` | measured facts and open questions behind the report |

## Install
```bash
pip install -r requirements.txt     # jax, numpy, pandas, tables, scikit-learn, matplotlib
```
CPU is fine — the models are small. (These were developed on CPU with JAX.)

## 1. Get the data
Download **VNAT** from MIT Lincoln Laboratory and unzip:
https://www.ll.mit.edu/r-d/datasets/vpnnonvpn-network-application-traffic-dataset-vnat

You only need the dataframe file (not the 36 GB of PCAPs):
`VNAT_Dataframe_release_1.h5`.

> If the column names in the dataframe differ from what `data.py` expects, it
> prints the real column list on load — tell me and I'll map them (the loader
> already matches columns by keyword: *time / size / dir / file*).

## 2. Run
```bash
# smoke test, no data needed — checks the whole pipeline runs:
python jrun.py --synthetic --out milestone/results --epochs 3

# real run:
python jrun.py --h5 /path/to/VNAT_Dataframe_release_1.h5 --out milestone/results \
               --N 8 --Nheavy 32 --epochs 15 --target-escalation 0.10
```
This writes `milestone/results/`: `results.json`, `clean_table.tex`,
`attack_table.tex`, `budget_curve.pdf`, `numbers.tex`.

## 3. Build the report
```bash
cd milestone && latexmk -pdf main.tex
```
After a real run, open `main.tex` and set `\draftbannerfalse` (removes the
synthetic-data note). Everything else fills in from `results/`.

## Key knobs
- `--N`, `--Nheavy`: packets seen by light / heavy model.
- `--target-escalation`: clean escalation rate τ is calibrated to (the cheap
  operating point the attack targets).
- attack budgets (`eps_s ∈ {0.05,0.1,0.2,0.5}`) and `eps_t` (ms) are in `jrun.py`.

## Data note
The VNAT dataframe is not in this repository (its page states no license, so I do not
redistribute it). Download it from the link above and put it next to the scripts.
The committed `milestone/results/` and `final/results/seed*.json` are real VNAT runs.

## Final report
```bash
# all final experiments, one JSON per capture-level split (about 2-3 min per seed on CPU)
python final_experiments.py --h5 VNAT_Dataframe_release_1.h5 --out final/results --seeds 0 1 2 3 4 5 6 7 8 9
# tables, figures and a text summary for the report
python final_report.py --results final/results --out final/report/results
cd final/report && latexmk -pdf main.tex      # or: tectonic main.tex
```
`final/ANALYSIS_NOTES.md` lists the measured facts behind the report. The milestone
numbers in `milestone/` come from `jrun.py ... --seed 1`.
Tested with jax 0.7.2 (jax 0.12 failed to import on Windows here).
