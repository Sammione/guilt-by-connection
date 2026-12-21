# Guilt by Connection: code and results (version 3)

Simulation code and raw results for **"Guilt by Connection: Graph Neural Networks Re-learn a Country Penalty in ESG Ratings Through Company Networks, Even When Country Is Removed"** (Samuel Omolaiye, 2026, working paper, second revision).

Firm attributes and ratings are synthetic. The real-network test uses public GLEIF Legal Entity Identifier data (CC0), reduced to country codes and direct-parent links (`data/gleif_network.npz`, December 2026 files). GCN, GraphSAGE, relation-aware GraphSAGE and GAT are implemented in plain PyTorch (no torch_geometric), together with two network-free references: a plain MLP and an MLP on precomputed neighbour averages. Everything runs on CPU.

Repository: https://github.com/Sammione/guilt-by-connection

## Setup
```
pip install -r requirements.txt
```

## Files
| File | Purpose |
|---|---|
| `gbc.py` | Core library and main grid: the single simulator and network generator, models, training, measures (penalty, probe, per-firm rewiring with a same-group control), mitigations |
| `gbc2.py` | Revision experiments and controls: penalty size and form, realistic/weighted/directed networks, typed relationships, mitigations, unseen firms, placebos, population size |
| `run_all.py` | Runs every experiment in parallel (one job per setting and seed) and writes `results/*.jsonl` |
| `structure.py` | Clustering and degree by group across population sizes (`results/structure.json`) |
| `gleif_extract.py` | Builds `data/gleif_network.npz` (country and direct-parent links only) from GLEIF's public golden copy; needs internet access |
| `realnet.py` | Real-network test (paper Section 5.12): GLEIF corporate-group links and countries with simulated attributes and ratings |
| `stats.py` | Aggregates all results into `results/stats.json` (means, 95% intervals, paired t-tests, exact sign tests, Spearman trends) |
| `figs.py`, `eqs.py` | Figures and equation images used in the paper (`figures/`) |
| `results/` | The exact raw results reported in the paper (one JSON line per run) and `stats.json` |
| `CHANGES.md`, `Changes_v2_to_v3.md` | What changed from version 2 and why, and which numbers moved |

## Reproduce every result
```
python run_all.py --workers 4        # all experiments; about 1 hour 50 minutes on 4 CPU cores
python structure.py results           # network shape by group, about a minute
python realnet.py --data data/gleif_network.npz --seeds 10 --workers 4   # real network, about 1 hour on 4 cores
python stats.py results
python figs.py results figures && python eqs.py figures
```
Single experiments can also be run sequentially, for example:
```
python gbc.py --feat_bias 0.5 --seeds 30 --out res_fb05.jsonl     # main grid, weak proxy
python gbc2.py --exp placebo                                        # controls (20 runs by default)
```
Seeds are fixed (0 to N−1) and every run seeds its own random streams, so parallel and sequential runs give the same results, up to small floating-point differences across library versions. Results in `results/` were produced with Python 3.13, torch 2.16, numpy 2.5.3, scipy 1.18.1, scikit-learn 1.10.0 and matplotlib 3.11.2 on CPU.

## Citation
See `CITATION.cff`. Licence: MIT.
