"""All figures in the paper, from results/stats.json. Writes figures/*.png."""
import json, os, sys
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Patch
from matplotlib.lines import Line2D

D = sys.argv[1] if len(sys.argv) > 1 else 'results'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'figures'
os.makedirs(OUT, exist_ok=True)
BLUE, DARK, MUTED, RED = '#2a6fdb', '#1f2933', '#6b7280', '#d14343'
COL = {'MLP': '#9aa0a6', 'AggMLP': '#334155', 'GCN': '#e8833a', 'GraphSAGE': '#2f9e6f', 'GAT': '#8b5cf6', 'R-GraphSAGE': '#0e7490'}
LAB = {'MLP': 'MLP', 'AggMLP': 'MLP on neighbour averages', 'GCN': 'GCN', 'GraphSAGE': 'GraphSAGE', 'GAT': 'GAT', 'R-GraphSAGE': 'R-GraphSAGE'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#9aa0a6', 'axes.labelcolor': DARK, 'xtick.color': DARK, 'ytick.color': DARK})
S = json.load(open(os.path.join(D, 'stats.json'))); C = S['cells']
HS = [0.0, 0.25, 0.5, 0.75, 0.9]; FBS = [0.0, 0.5, 1.0]
M5 = ['MLP', 'AggMLP', 'GCN', 'GraphSAGE', 'GAT']; G4 = ['AggMLP', 'GCN', 'GraphSAGE', 'GAT']


def g(key, k='penalty'):
    v = C.get(key, {}).get(k); return (v[0], v[1]) if v else (np.nan, 0)
def main(fb, h, st, m, k='penalty'): return g(f'main|fb={fb}|h={h}|{st}|{m}', k)
def EH(fb, h): return C[f'META|main|fb={fb}|h={h}']['edge_homophily'][0]
def save(fig, name): fig.savefig(os.path.join(OUT, f'{name}.png'), dpi=220, bbox_inches='tight'); plt.close(fig)
def legend_models(ax, models, **kw):
    ax.legend([Line2D([], [], color=COL[m], marker='o', ms=4, lw=1.6, ls='--' if m == 'AggMLP' else '-') for m in models],
              [LAB[m] for m in models], frameon=False, fontsize=7.6, **kw)


# Fig 1: mechanism (illustration)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9)); rng = np.random.default_rng(3)
for ax, (title, h) in zip(axs, [('Country removed, links ignore region', 0.0), ('Country removed, links cluster by region', 0.9)]):
    ax.set_xlim(0, 10); ax.set_ylim(0, 7); ax.axis('off'); ax.set_title(title, fontsize=9.5, weight='bold', loc='left')
    pts = [(rng.uniform(0.6, 4.4), rng.uniform(0.8, 6.2), 1) for _ in range(9)] + [(rng.uniform(5.6, 9.4), rng.uniform(0.8, 6.2), 0) for _ in range(12)]
    for i, (x1, y1, a1) in enumerate(pts):
        for j, (x2, y2, a2) in enumerate(pts):
            if j <= i: continue
            same = a1 == a2; d = np.hypot(x1 - x2, y1 - y2)
            p = 0.5 if h == 0 else (0.55 if same else 0.03)
            if rng.random() < p * np.exp(-d / 3.2): ax.plot([x1, x2], [y1, y2], color='#c9ced6', lw=0.8, zorder=1)
    for x, y, a in pts: ax.add_patch(Circle((x, y), 0.28, color=BLUE if a else '#cbd5e1', zorder=2))
    ax.text(2.5, 0.1, 'African firms', ha='center', fontsize=8, color=BLUE); ax.text(7.5, 0.1, 'Other firms', ha='center', fontsize=8, color=MUTED)
save(fig, 'fig1_mechanism')

# Fig 2: penalty learned vs homophily, three proxy strengths
fig, axs = plt.subplots(1, 3, figsize=(8.4, 3.1), sharey=True)
PTITLE = {0.0: 'No proxy (β = 0)', 0.5: 'Weak proxy (β = 0.5)', 1.0: 'Strong proxy (β = 1)'}
for ax, fb in zip(axs, FBS):
    xs = [EH(fb, h) for h in HS]; am, ae = main(fb, 0.0, 'aware', 'MLP')
    ax.axhspan(am - ae, am + ae, color='#fde2e2'); ax.axhline(am, color=RED, lw=1, ls='--'); ax.axhline(0, color='#9aa0a6', lw=0.6)
    for m in M5:
        ms = [main(fb, h, 'unaware', m) for h in HS]
        ax.errorbar(xs, [a for a, b in ms], yerr=[b for a, b in ms], color=COL[m], marker='o', ms=3.3, lw=1.5, capsize=2,
                    ls='--' if m == 'AggMLP' else '-')
    ax.set_title(PTITLE[fb], fontsize=9.5, weight='bold', loc='left'); ax.set_ylim(-30, 112)
axs[1].set_xlabel('Share of links within group')
axs[0].set_ylabel('Country penalty learned\n(% of the penalty in the labels)')
axs[0].text(0.59, 104, 'Country given explicitly', fontsize=7.3, color=RED, va='bottom')
legend_models(axs[2], M5, loc='center left', bbox_to_anchor=(1.0, 0.5))
fig.tight_layout(); save(fig, 'fig2_penalty')

# Fig 3: probe AUC
fig, axs = plt.subplots(1, 3, figsize=(8.4, 2.9), sharey=True)
for ax, fb in zip(axs, FBS):
    xs = [EH(fb, h) for h in HS]
    for m in M5:
        ms = [main(fb, h, 'unaware', m, 'probe_auc') for h in HS]
        ax.errorbar(xs, [a for a, b in ms], yerr=[b for a, b in ms], color=COL[m], marker='o', ms=3.3, lw=1.5, capsize=2, ls='--' if m == 'AggMLP' else '-')
    ax.axhline(0.5, color='#9aa0a6', lw=0.6, ls=':'); ax.set_title(PTITLE[fb], fontsize=9.5, weight='bold', loc='left')
    ax.set_ylim(0.4, 1.02)
axs[1].set_xlabel('Share of links within group')
axs[0].set_ylabel('Country recoverable from\nthe representation (AUC)')
legend_models(axs[2], M5, loc='center left', bbox_to_anchor=(1.0, 0.5))
fig.tight_layout(); save(fig, 'fig3_probe')

# Fig 4: per-firm rewiring with the same-group control, weak proxy
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.0), sharey=True)
xs = np.arange(len(HS)); w = 0.19
for ax, tag, title in ((axs[0], 'afr', 'African firm relinked'), (axs[1], 'non', 'Non-African firm relinked')):
    for k, m in enumerate(G4):
        cr = [main(0.5, h, 'unaware', m, f'rewire_gain_{tag}') for h in HS]
        sm = [main(0.5, h, 'unaware', m, f'rewire_same_{tag}') for h in HS]
        off = (k - 1.5) * w
        ax.bar(xs + off, [v[0] for v in cr], w, yerr=[v[1] for v in cr], color=COL[m], capsize=1.2, error_kw=dict(lw=0.6))
        ax.scatter(xs + off, [v[0] for v in sm], marker='_', s=60, color=DARK, zorder=3, lw=1.6)
    ax.axhline(0, color=DARK, lw=0.6); ax.set_xticks(xs, [f'{EH(0.5, h):.2f}' for h in HS]); ax.set_xlabel('Share of links within group')
    ax.set_title(title, fontsize=9.5, weight='bold', loc='left')
axs[0].set_ylabel('Change in that firm\'s predicted score\n(% of the label penalty)')
axs[1].legend([Patch(color=COL[m]) for m in G4] + [Line2D([], [], marker='_', ls='', color=DARK, ms=9, mew=1.6)],
              [LAB[m] for m in G4] + ['control: same-group\npartners'],
              frameon=False, fontsize=7.2, loc='upper left', bbox_to_anchor=(1.0, 1.0))
fig.tight_layout(); save(fig, 'fig4_rewiring')

# Fig 5: accuracy and leakage
fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.8), gridspec_kw=dict(width_ratios=[1.35, 1]))
ax = axs[0]; x = np.arange(len(HS))
for k, m in enumerate(M5):
    v = [main(0.5, h, 'unaware', m, 'rmse_true') for h in HS]
    ax.bar(x + (k - 2) * 0.16, [a for a, b in v], 0.16, yerr=[b for a, b in v], color=COL[m], capsize=1.2, error_kw=dict(lw=0.6))
ax.set_xticks(x, [f'{EH(0.5, h):.2f}' for h in HS]); ax.set_xlabel('Share of links within group'); ax.set_ylabel('Error against true quality\n(RMSE, SD units)')
ax.set_ylim(0, 1.08); ax.set_title('Accuracy', fontsize=9.5, weight='bold', loc='left')
ax.legend([Patch(color=COL[m]) for m in M5], ['MLP', 'MLP on nbr. averages', 'GCN', 'GraphSAGE', 'GAT'], frameon=False, fontsize=6.8,
          ncol=3, loc='upper left', bbox_to_anchor=(0.0, 1.0), handlelength=1.0, columnspacing=0.8)
ax = axs[1]
for m in M5:
    r, re = main(0.5, 0.9, 'unaware', m, 'rmse_true'); p, pe = main(0.5, 0.9, 'unaware', m)
    ax.errorbar(r, p, xerr=re, yerr=pe, fmt='o', color=COL[m], ms=6, capsize=2)
    off = {'AggMLP': (-4, 8), 'GraphSAGE': (-8, -12)}.get(m, (6, 2)); ha = 'right' if m in ('AggMLP', 'GraphSAGE') else 'left'
    ax.annotate(LAB[m].replace('MLP on neighbour averages', 'MLP on nbr. averages'), (r, p), textcoords='offset points', xytext=off, fontsize=7.2, color=DARK, ha=ha)
ax.set_xlabel('RMSE against true quality'); ax.set_ylabel('Penalty learned (%)'); ax.set_xlim(0.2, 0.95); ax.set_ylim(-10, 100)
ax.set_title('Accuracy vs bias, highest homophily', fontsize=9.5, weight='bold', loc='left')
fig.tight_layout(); save(fig, 'fig5_accuracy')

# Fig 6: robustness across penalty and network scenarios
scen = [('Main (δ = 0.5)', 'main|fb=0.5|h={h}'), ('δ = 0.25', 'delta|delta=0.25|h={h}'), ('δ = 1.0', 'delta|delta=1.0|h={h}'),
        ('Sector-specific', 'form|form=sector|h={h}'), ('Nonlinear', 'form|form=nonlinear|h={h}'),
        ('Hubs + multinationals', 'network|w=False|dir=False|h={h}'), ('+ weighted links', 'network|w=True|dir=False|h={h}'),
        ('+ directed links', 'network|w=True|dir=True|h={h}')]
fig, axs = plt.subplots(1, 5, figsize=(7.8, 3.6), sharey=True)
for ax, m in zip(axs, M5):
    for j, (lab, spec) in enumerate(scen):
        for h, col in ((0.0, '#c3c8cf'), (0.9, COL[m] if m != 'MLP' else '#4b5563')):
            mu, e = g(spec.format(h=h) + f'|unaware|{m}')
            ax.errorbar(mu, -j, xerr=e, fmt='o', color=col, ms=4.5, capsize=2, lw=1)
    ax.axvline(0, color='#9aa0a6', lw=0.6); ax.set_title(LAB[m].replace('MLP on neighbour averages', 'MLP on nbr. avg.'), fontsize=8.8, weight='bold', loc='left')
    ax.set_xlim(-30, 110); ax.set_xlabel('Penalty learned (%)', fontsize=8)
axs[0].set_yticks([-j for j in range(len(scen))], [s[0] for s in scen], fontsize=8.2)
fig.legend([Line2D([], [], marker='o', ls='', color='#c3c8cf'), Line2D([], [], marker='o', ls='', color=DARK)],
           ['Links ignore region (h = 0)', 'Strongly regional links (h = 0.9)'], frameon=False, fontsize=8, loc='upper center', ncol=2, bbox_to_anchor=(0.55, 1.05))
fig.tight_layout(); save(fig, 'fig6_robust')

# Fig 7: relationship types
rels = ['ownership', 'lending', 'supplier', 'common investor']
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9)); ax = axs[0]
for m, mk in (('GraphSAGE', 'o'), ('GAT', 's')):
    xs, ys, es = [], [], []
    for rel in rels:
        hom = C[f'META|relations|only {rel}'][f'relhom_{rel}'][0]; mu, e = g(f'relations|only {rel}|unaware|{m}')
        xs.append(hom); ys.append(mu); es.append(e)
    ax.errorbar(xs, ys, yerr=es, fmt=mk, color=COL[m], label=m, capsize=2, ms=5)
    if m == 'GraphSAGE':
        for x_, y_, rel in zip(xs, ys, rels): ax.annotate(rel, (x_, y_), textcoords='offset points', xytext=(6, -10), fontsize=7.5, color=MUTED)
ax.axhline(0, color='#9aa0a6', lw=0.6); ax.set_xlabel('Share of links within group, this type only'); ax.set_ylabel('Penalty learned (%)')
ax.set_title('One relationship type at a time', fontsize=9.5, weight='bold', loc='left'); ax.legend(frameon=False, fontsize=8)
ax = axs[1]; x = np.arange(len(rels) + 1)
for k, m in enumerate(['GraphSAGE', 'GAT']):
    vals = [g(f'relations|all relations|unaware|{m}')] + [g(f'relations|without {r}|unaware|{m}') for r in rels]
    ax.bar(x + (k - 0.5) * 0.36, [v[0] for v in vals], 0.36, yerr=[v[1] for v in vals], color=COL[m], capsize=2)
ax.set_xticks(x, ['All four'] + ['Without\n' + r.replace(' ', '\n') for r in rels], fontsize=7.4)
ax.set_title('Leaving one type out', fontsize=9.5, weight='bold', loc='left'); ax.axhline(0, color='#9aa0a6', lw=0.6)
fig.tight_layout(); save(fig, 'fig7_relations')

# Fig 8: mitigations
M4 = ['MLP', 'GCN', 'GraphSAGE', 'GAT']
meths = [('unaware', 'None'), ('aware-then-neutral', 'Aware → neutral'), ('adversarial', 'Adversarial λ=1'),
         ('adversarial (strong)', 'Adversarial λ=5'), ('feature-masking', 'Feature masking'), ('edge-dropping', 'Edge dropping')]
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.1), sharey=True)
for ax, fb in zip(axs, (0.5, 0.0)):
    x = np.arange(len(meths)); w = 0.2
    for k, m in enumerate(M4):
        vals = [g(f'mitigation|fb={fb}|h=0.9|{st}|{m}') for st, _ in meths]
        ax.bar(x + (k - 1.5) * w, [v[0] for v in vals], w, yerr=[v[1] for v in vals], color=COL[m], label=m, capsize=1.2, error_kw=dict(lw=0.6))
    ax.set_xticks(x, [l for _, l in meths], fontsize=7.4, rotation=25, ha='right'); ax.axhline(0, color=DARK, lw=0.6)
    ax.set_title(PTITLE[fb] + ', h = 0.9', fontsize=9.5, weight='bold', loc='left')
axs[0].set_ylabel('Penalty learned (%)'); axs[1].legend(frameon=False, fontsize=7.6, ncol=2, loc='upper right')
fig.tight_layout(); save(fig, 'fig8_mitigation')

# Fig 9: unseen firms
fig, ax = plt.subplots(figsize=(7.4, 2.7)); hs = (0.0, 0.5, 0.9); x = np.arange(3); w = 0.085; k = 0
for st, lab, alpha in (('unaware', 'country removed', 1.0), ('aware-then-neutral', 'aware → neutral', 0.4)):
    for m in M5:
        vals = [g(f'inductive|h={h}|{st}|{m}') for h in hs]
        ax.bar(x + (k - 4.5) * w, [v[0] for v in vals], w, yerr=[v[1] for v in vals], color=COL[m], alpha=alpha, capsize=1.0,
               error_kw=dict(lw=0.5), label=f'{LAB[m]}, {lab}')
        k += 1
ax.set_xticks(x, ['h = 0', 'h = 0.5', 'h = 0.9']); ax.axhline(0, color=DARK, lw=0.6); ax.set_ylabel('Penalty learned for\nnew firms (%)')
ax.legend(frameon=False, fontsize=6.5, ncol=2, loc='upper left', bbox_to_anchor=(0, 1.08))
save(fig, 'fig9_inductive')

# Fig 10: audit framework
fig, ax = plt.subplots(figsize=(7.4, 2.5)); ax.axis('off'); ax.set_xlim(0, 100); ax.set_ylim(0, 30)
steps = [('1. Measure', 'within-group share\nof links, for each\nrelationship type'), ('2. Probe', 'can region be\nread from the\nrepresentations?'),
         ('3. Rewire', 'does a score move\nwhen only the\npartners\' group\nchanges? (with a\nsame-group control)'),
         ('4. Compare', 'group gaps against\na quality reference,\nnot just accuracy'), ('5. Mitigate', 'and re-test, also\nfor firms that\njoin later')]
for i, (t, d_) in enumerate(steps):
    x0 = 1 + i * 19.8
    ax.add_patch(FancyBboxPatch((x0, 3), 17.2, 23, boxstyle='round,pad=0.4,rounding_size=1.5', fc='#eef3fb' if i % 2 == 0 else 'white', ec=BLUE, lw=1.1))
    ax.text(x0 + 8.6, 22, t, ha='center', fontsize=9.5, weight='bold', color=DARK)
    ax.text(x0 + 8.6, 12.0, d_, ha='center', va='center', fontsize=6.9, color=MUTED, linespacing=1.3)
    if i < 4: ax.annotate('', (x0 + 19.4, 14.5), (x0 + 17.8, 14.5), arrowprops=dict(arrowstyle='-|>', color=MUTED, lw=1))
save(fig, 'fig10_audit')

# Fig 11: controls - placebos and population size
PV = [('reference', 'Refer-\nence'), ('zero penalty', 'Zero\npenalty'), ('shuffled group', 'Shuffled\ngroup'),
      ('region-centred features', 'Region-\ncentred')]
fig, axs = plt.subplots(1, 3, figsize=(8.4, 3.0), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
for ax, fb in zip(axs[:2], (0.0, 0.5)):
    x = np.arange(len(PV)); w = 0.16
    for k, m in enumerate(M5):
        vals = [g(f'placebo|fb={fb}|{v}|unaware|{m}') for v, _ in PV]
        ax.bar(x + (k - 2) * w, [v[0] for v in vals], w, yerr=[v[1] for v in vals], color=COL[m], capsize=1.0, error_kw=dict(lw=0.5))
    ax.set_xticks(x, [l for _, l in PV], fontsize=6.6); ax.axhline(0, color=DARK, lw=0.6)
    ax.set_title(PTITLE[fb], fontsize=9.2, weight='bold', loc='left'); ax.set_ylim(-25, 105)
axs[0].set_ylabel('Penalty learned (%)\n(δ = 0: % of a 0.5 SD penalty)')
ax = axs[2]; NS = (1000, 2000, 4000, 8000)
for fb, ls in ((0.0, ':'), (0.5, '-')):
    for m in M5:
        vals = [g(f'nsize|fb={fb}|n={n}|unaware|{m}') for n in NS]
        ax.errorbar(NS, [v[0] for v in vals], yerr=[v[1] for v in vals], color=COL[m], marker='o', ms=3, lw=1.3, ls=ls, capsize=1.5)
ax.set_xscale('log'); ax.set_xticks(NS, ['1k', '2k', '4k', '8k']); ax.minorticks_off(); ax.axhline(0, color=DARK, lw=0.6)
ax.set_xlabel('Number of firms'); ax.set_title('Population size', fontsize=9.2, weight='bold', loc='left'); ax.set_ylim(-25, 105)
ax.legend([Line2D([], [], color=COL[m], lw=1.5) for m in M5] + [Line2D([], [], color=DARK, ls='-'), Line2D([], [], color=DARK, ls=':')],
          [LAB[m].replace('MLP on neighbour averages', 'MLP on nbr. avg.') for m in M5] + ['weak proxy', 'no proxy'],
          frameon=False, fontsize=6.6, loc='upper left', bbox_to_anchor=(1.0, 1.0))
fig.tight_layout(); save(fig, 'fig11_controls')
# Fig 12: real network (GLEIF corporate groups) against the simulation
if 'realnet|reference|unaware|GCN' in C:
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.0), gridspec_kw=dict(width_ratios=[0.8, 2.2]))
    ax = axs[0]; RS = C['META|realnet|structure']
    sim = [RS['sim_afr_deg_mean'][0], 100 * RS['sim_afr_nbr_afr_share'][0]]
    real = [RS['afr_deg_mean'][0], 100 * RS['afr_nbr_afr_share'][0]]
    x = np.arange(2); w = 0.36
    ax.bar(x - w / 2, sim, w, color='#cbd5e1', label='Simulation, h = 0.9'); ax.bar(x + w / 2, real, w, color=BLUE, label='Real network')
    for i in range(2):
        ax.text(x[i] - w / 2, sim[i] + 2, f'{sim[i]:.0f}' if i else f'{sim[i]:.1f}', ha='center', fontsize=7.2)
        ax.text(x[i] + w / 2, real[i] + 2, f'{real[i]:.0f}' if i else f'{real[i]:.1f}', ha='center', fontsize=7.2)
    ax.set_xticks(x, ['Links per\nAfrican firm', '% of those links\nto African firms'], fontsize=7.4); ax.set_ylim(0, 112)
    ax.set_title("African firms' links", fontsize=9.2, weight='bold', loc='left'); ax.legend(frameon=False, fontsize=6.8, loc='upper left')
    ax = axs[1]
    SETS = [('main|fb=0.5|h=0.9|unaware|{}', 'Simulation\nweak proxy'), ('realnet|reference|unaware|{}', 'Real network\nweak proxy'),
            ('realnet|strong proxy|unaware|{}', 'Real network\nstrong proxy'), ('realnet|no proxy|unaware|{}', 'Real network\nno proxy'),
            ('realnet|shuffled group|unaware|{}', 'Real network\nshuffled group')]
    x = np.arange(len(SETS)); w = 0.16
    for k, m in enumerate(M5):
        vals = [g(t.format(m)) for t, _ in SETS]
        ax.bar(x + (k - 2) * w, [v[0] for v in vals], w, yerr=[v[1] for v in vals], color=COL[m], capsize=1.0, error_kw=dict(lw=0.5), label=LAB[m])
    ax.set_xticks(x, [l for _, l in SETS], fontsize=7.0); ax.axhline(0, color=DARK, lw=0.6); ax.set_ylim(-15, 100)
    ax.set_ylabel('Penalty learned (%)'); ax.set_title('Penalty learned with country removed', fontsize=9.2, weight='bold', loc='left')
    ax.legend(frameon=False, fontsize=6.8, loc='upper right')
    fig.tight_layout(); save(fig, 'fig12_realnet')
print('figures written to', OUT)
