# Changes from version 2 to version 3

## Code fixes
1. **One simulator.** `gbc.py` and `gbc2.py` each had their own network generator. There is now a single `make_graph` in `gbc.py`, used by every experiment. It draws random numbers in the same order as the version 2 revision generator, so revision experiments reproduce their old results where the method did not change (checked: penalty size 1.0, h = 0.9, seed 0 gives the same MLP, GCN and GraphSAGE numbers to three decimals).
2. **Counterfactual rewiring.** Version 2 rewired all African test firms at once, added new undirected links of weight 1 whatever the network, and matched only out-degree. Rewiring is now done firm by firm (60 random test firms per group in each run): only that firm's links change, and each replacement keeps the link's direction, weight and relationship type. In undirected networks both directions are replaced; in directed networks the links the firm receives information through are replaced.
3. **Rewiring control.** Rewiring creates graphs the model never saw, which can move scores for reasons unrelated to group. Each firm is now also relinked to random firms of its own group, and the paper reports the cross-group effect, the same-group effect and their difference.
4. **Feature masking.** Version 2 always removed the feature most associated with country, even when no proxy existed; with no proxy it removed a feature that affects true quality in 18 of 20 runs (controversy in 6, a sector indicator in 8), and the inert proxy column in only 2. It now removes a feature only if its association with country is significant on the labelled firms after a Bonferroni correction, and removes nothing otherwise.
5. **No use of test firms' country.** Masking and edge dropping read the country of test firms. Both now use only the labelled (training) firms.
6. **Edge dropping.** Now drops only within-group links among labelled firms.
7. **Dead code removed.** `_old_wrapper`, `PA_SAMPLER`, an unused import, and the duplicate `stats2.py` and `figs2.py` (merged into `stats.py` and `figs.py`).
8. **Parallel runner.** `run_all.py` runs every experiment with fixed seeds; results do not depend on scheduling.

## New baselines and controls
- **MLP on neighbour averages** (AggMLP): an MLP given each firm's own features and the averages of its partners' and partners-of-partners' features ([x, Mx, M²x], as in simplified graph convolution). It uses the network without message passing and fits as well as the plain MLP, so it separates "uses the network" from "fits badly".
- **Placebos** (20 runs each, h = 0.9, no proxy and weak proxy): zero penalty (penalty = 0), shuffled group (a random 30% of firms carry the penalty and proxy, unrelated to region), and region-centred features.
- **Population size** (1,000 to 8,000 firms, 10 runs each).
- **Unaware vs aware→neutral** now reported for the penalty-form experiment as well.

## Network structure check
- **`structure.py`** (new) measures local clustering and degree by group (h = 0.9, 10 seeds, 1,000 to 8,000 firms) and writes `results/structure.json`, which `stats.py` merges into `stats.json`. African firms, the largest region, have lower clustering than other firms at every size (0.012 against 0.020 at 2,000 firms), with equal average degree.

## What the controls showed
- Zero penalty: no model creates a group gap (every 95% interval includes zero).
- Shuffled group: with the penalty on firms unrelated to region, the network models learn no more than the plain MLP (1 to 4%).
- Region-centred features remove most of the no-proxy leak for the MLP on neighbour averages and GraphSAGE, but not for GAT; the no-proxy leak also shrinks as the population grows (GAT from 47% with 1,000 firms to 23% with 8,000). With the weak proxy the leak does not shrink (73 to 75% at 8,000 firms).

## Numbers that moved
`Changes_v2_to_v3.md` lists every reported number that moved, version 2 against version 3, and the claims that changed as a result.

## Version 3.2 (21 December 2026): real-network test
- **`realnet.py`** (new) repeats the experiment on real corporate-group links from GLEIF (170,811 entities, 128,098 direct-parent links; 1,473 African entities). Each run samples every group with an African entity plus random other groups up to 25,000 entities; attributes and ratings are simulated as in `make_graph`. Settings: weak proxy, strong proxy, no proxy, shuffled group, zero penalty; 10 runs each.
- **`gleif_extract.py`** (new) builds the data file from GLEIF's golden copy. `stats.py` and `figs.py` (Figure 12) read the new results.
- Result: models that use partners learned 6–11% of the penalty against 3.9% for the plain MLP (weak proxy), 15–20% against 9.3% (strong proxy); no excess with a shuffled group. African entities have 1.3 links on average, 51% of them to African entities.
