---
title: "Guilt by Connection: change log, version 2 to version 3.2"
---

::: {custom-style="Note line"}
What changed in the code and the paper, and which reported numbers moved. All version 3 numbers come from one complete rerun of the released code (780 runs).
:::

# 1. Code fixes

1. **One simulator.** The two scripts each had their own network generator. There is now one, used by every experiment. It reproduces the old revision results where the method did not change (penalty size 1.0, *h* = 0.9, seed 0: MLP, GCN and GraphSAGE identical to three decimals).
2. **Counterfactual rewiring rebuilt.** Version 2 rewired all African test firms at once, added undirected links of weight 1 in every network, and matched only out-degree. Rewiring is now firm by firm (60 random test firms per group per run), and each replacement link keeps its direction, weight and relationship type.
3. **Same-group rewiring control added.** Each firm is also relinked to random firms of its own group, to separate the effect of group from the effect of an unfamiliar graph. The paper now reports the net effect.
4. **Feature masking fixed.** Version 2 always removed the feature most associated with country. With no proxy, it removed a feature that affects true quality in 18 of 20 runs. It now removes a feature only when its association with country is significant on labelled firms (Bonferroni), and otherwise removes nothing.
5. **No test-firm country used.** Masking and edge dropping now use only labelled firms' country. Edge dropping removes only within-group links among labelled firms.
6. **Dead code and duplicates removed** (an unused wrapper, an unused sampler, an unused import; `stats2.py` and `figs2.py` merged into `stats.py` and `figs.py`). A parallel runner (`run_all.py`) runs everything with fixed seeds.

# 2. New baselines and controls

- **MLP on neighbour averages**, given each firm's features plus its partners' and partners-of-partners' averages. It fits as well as the plain MLP, so it separates "uses the network" from "fits badly".
- **Placebos** (20 runs each): zero penalty, shuffled group, region-centred features.
- **Population size**: 1,000 to 8,000 firms.
- **Neutralisation under sector-specific and nonlinear penalties**, to test the mitigation where the penalty is not a simple shift.

# 3. Changes to the paper

- The abstract, key findings, hypotheses table, results, discussion, limitations and conclusion were rewritten around the new numbers. Every number is filled in from the rerun's statistics file.
- New text states plainly that "train aware, predict neutral" works by construction when the penalty is an additive shift.
- New subsection on the controls, with a new table and figure; the results tables gain a column for the MLP on neighbour averages and for the same-group rewiring control.
- The structural-leakage explanation for the no-proxy result is now tested rather than asserted.
- Added reference: Wu et al. (2019), simplified graph convolution.
- The Zenodo archive placeholder is removed, since the paper goes to SSRN. The code and raw results are now at https://github.com/Sammione/guilt-by-connection, and the paper links to it. The AI-use declaration now says "both revisions".

# 4. Numbers that moved

::: {custom-style="Caption text"}
**Table A.** Main reported numbers, version 2 against version 3. Weak proxy, *h* = 0.9 unless stated.
:::

| Quantity | Version 2 | Version 3 |
|---|---|---|
| MLP, penalty learned (%) | 4.3 ± 2.0 | 4.3 ± 2.0 |
| MLP on neighbour averages (%) | not run | 77.7 ± 2.9 |
| GCN (%) | 62.3 ± 6.7 | 65.8 ± 8.4 |
| GraphSAGE (%) | 75.1 ± 3.4 | 75.2 ± 3.0 |
| GAT (%) | 71.5 ± 7.3 | 70.5 ± 6.9 |
| MLP with country (%) | 98.2 ± 2.6 | 98.2 ± 2.6 |
| Probe AUC, GCN / GraphSAGE / GAT | 0.94 / 0.94 / 0.96 | 0.94 / 0.94 / 0.97 |
| RMSE, GCN / GraphSAGE / GAT | 0.79 / 0.36 / 0.58 | 0.79 / 0.37 / 0.58 |
| Relink African firm, GCN / GraphSAGE / GAT (%) | 55.1 / 73.5 / 67.2 (all firms at once) | 58.0 / 77.5 / 70.9 (firm by firm); net of control 67 / 84 / 78 |
| Relink non-African firm (%) | −39.4 / −58.9 / −54.8 | −63.3 / −79.3 / −72.7 |
| Trend with homophily, Spearman ρ (GCN / GraphSAGE / GAT) | 0.83 / 0.94 / 0.86 | 0.80 / 0.94 / 0.86 |
| No proxy, GAT / GCN / GraphSAGE (%) | 49.4 / 21.9 / 14.5 | 44.9 / 19.8 / 16.7 |
| Strong proxy, MLP (%) | 14.5 | 14.5 |
| δ = 0.25, GCN / GraphSAGE / GAT (%) | 58.1 / 57.5 / 57.2 | 58.1 / 57.5 / 56.6 |
| δ = 1.0, GCN / GraphSAGE / GAT (%) | 67.9 / 78.3 / 75.0 | 67.9 / 78.3 / 74.9 |
| Sector-specific, GCN / GraphSAGE / GAT (%) | 70.1 / 66.8 / 73.6 | 70.1 / 66.8 / 74.0 |
| Nonlinear, GCN / GraphSAGE / GAT (%) | 62.8 / 70.4 / 72.0 | 62.6 / 70.4 / 71.2 |
| Hubs + multinationals, GCN / GraphSAGE / GAT (%) | 58.3 / 52.0 / 66.1 | 58.0 / 52.0 / 65.9 |
| + weighted links (%) | 42.6 / 43.5 / 64.4 | 42.6 / 43.5 / 63.7 |
| + directed links (%) | 11.2 / 21.5 / 46.2 | 11.2 / 21.5 / 45.3 |
| Train aware, predict neutral (%) | −4.6 / −0.8 / −9.3 | −4.9 / −0.8 / −9.2 |
| Adversarial λ = 5 (%) | 57.9 / 49.5 / 35.4 | 57.9 / 49.5 / 35.4 |
| Feature masking (%) | 19.3 / 19.2 / 37.5 | 19.1 / 19.2 / 38.4 |
| Edge dropping (%) | 56.8 / 40.8 / 53.2 | 63.2 / 54.6 / 61.1 |
| Firms joining later, GCN / GraphSAGE / GAT (%) | 55 / 60 / 64 | 55 / 60 / 63 |
| Training with country removed, range at h = 0.9 (H4) | −13% to 3% | −9 to −1% |

::: {custom-style="Note line"}
Version 2 relinked all African test firms at once with undirected links; version 3 relinks firm by firm, keeps link direction and weight, and adds a same-group control, so the relinking rows are not like for like. Values are means; ± gives the 95% interval.
:::

# 5. Claims that changed

- **Not specific to GNNs.** The MLP on neighbour averages learned as much of the penalty as the GNNs. The title and framing still name GNNs, but the paper now says that any model summarising a firm's partners carries the risk.
- **Leakage without a proxy is partly a small-population effect.** The region-centred control removed most of it for the MLP on neighbour averages and GraphSAGE but not for GAT, and it shrank as the population grew (GAT from about 47% with 1,000 firms to 23% with 8,000). Version 2's claim that structure alone carries the penalty is softened.
- **The neutralising mitigation works by construction for an additive penalty.** It is still the best mitigation, but the paper now says why, and tests it under sector-specific and nonlinear penalties, where it is less clean.
- **Edge dropping is weaker than reported** once it uses only labelled firms' country.
- **The relinking effect holds against its control**, and is stated net of it.


# 6. Version 3.1 (20 December 2026): consistency fixes

No experiment was rerun and no result changed. Each fix was checked against the result files.

1. **Relinking range.** The abstract, key findings, H3, Section 5.4 and Table 11 now all give 67–84% for the three GNNs (86% for the MLP on neighbour averages); some places had said 67–86%.
2. **Section 5.10.** "With and without a proxy" is now "with the weak proxy and with none", and a sentence adds that with the strong proxy in the main grid the MLP on neighbour averages still kept 15% after neutralising.
3. **H4.** The range now says "(main grid, 30 runs)", which is why it differs from Section 5.10.
4. **H7.** "1–−1%" is now "−1 to 1%"; ranges are now written low to high everywhere.
5. **Section 5.4.** Non-African firms' scores are now "lowered by 67–85%" instead of "by −85 to −67%".
6. **Section 5.2.** "30, 30 and 30 of 30 runs" is now "in all 30 runs".
7. **Abstract.** The leak without a proxy "shrank" rather than "faded" as the population grew (GAT still learned 23% with 8,000 firms).
8. **Table 7.** A note explains that the region-centred rows match for β = 0 and β = 0.5 because centring within region removes the proxy exactly.
9. **Tables 9 and 10.** The captions say these 10 runs are separate from the 30 runs in Table 5, which is why the plain MLP shows 0.7% there and 4.3% in Table 5.
10. **Reproducibility.** Section 4.9 and the declarations now say that numbers can differ slightly on other machines or library versions. Rerunning GCN and GAT on the same setup reproduced the stored results exactly (two seeds, each run twice), so the text does not claim run-to-run differences.
11. **Running header.** Now reads "Working paper, second revision, December 2026", matching page 1.

# 7. Version 3.2 (21 December 2026): a real company network

New experiment, new Section 4.9 and Section 5.12, Table 12 and Figure 12. No earlier result changed.

- **Data.** Public GLEIF Legal Entity Identifier data: 170,811 entities, 128,098 active direct-parent links, 1,473 African entities. Each run takes every corporate group with an African entity plus random other groups, 25,000 entities in all. The network and countries are real; attributes and ratings are simulated as before.
- **Result.** With the weak proxy the plain MLP learned 3.9% of the penalty and the models that use partners 6–11%; with the strong proxy 9.3% against 15–20%. With a shuffled group there was no excess over the MLP. The leak is about a tenth of the simulation's, because African entities have 1.3 links on average and 51% of them go to African entities, against about 10 and 93% in the simulation.
- **Text.** The abstract, key findings, contributions, discussion, limitations, future work, conclusion and data statement now report this result; the abstract was shortened to keep it on page 1. GLEIF (2026) added to the references.
- **Code.** New `realnet.py` and `gleif_extract.py`; the data file is in `data/`.
