"""Aggregate all results (results/*.jsonl) into results/stats.json.

Cells: means with 95% intervals (1.96 x standard error across runs) for every experiment, setting, model and
measure. Tests: paired t-tests and exact sign tests on the same runs, Spearman trends."""
import json, glob, collections, os, sys
import numpy as np
from scipy import stats

D = sys.argv[1] if len(sys.argv) > 1 else 'results'
METRICS = ('penalty', 'gap', 'rmse_true', 'probe_auc', 'rewire_gain_afr', 'rewire_same_afr', 'rewire_net_afr',
           'rewire_gain_non', 'rewire_same_non', 'rewire_net_non')


def ci(v):
    v = np.asarray(v, float); m = float(v.mean())
    e = float(1.96 * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0
    return [m, e, int(len(v))]


def cfg_key(r):
    c = r['cfg']; e = r['exp']
    return {'main': lambda: f"fb={c['feat_bias']}|h={c['h']}",
            'delta': lambda: f"delta={c['delta']}|h={c['h']}",
            'form': lambda: f"form={c['penalty_form']}|h={c['h']}",
            'network': lambda: f"w={c['weighted']}|dir={c['directed']}|h={c['h']}",
            'relations': lambda: r['variant'],
            'mitigation': lambda: f"fb={c['feat_bias']}|h={c['h']}",
            'inductive': lambda: f"h={c['h']}",
            'placebo': lambda: f"fb={c['feat_bias']}|{c['variant']}",
            'nsize': lambda: f"fb={c['feat_bias']}|n={c['n']}",
            'realnet': lambda: r['setting_name']}[e]()


raw = collections.defaultdict(lambda: collections.defaultdict(dict))     # key -> metric -> {seed: value}
meta = collections.defaultdict(lambda: collections.defaultdict(list))
masked = collections.defaultdict(list)
for f in sorted(glob.glob(os.path.join(D, '*.jsonl'))):
    if f.endswith('_describe.jsonl'): continue
    for l in open(f):
        r = json.loads(l); ck = cfg_key(r); e = r['exp']
        for x in r['rows']:
            k = f"{e}|{ck}|{x['setting']}|{x['model']}"
            for m in METRICS:
                if m in x: raw[k][m][r['seed']] = x[m]
            if 'masked_feature' in x: masked[k].append(x['masked_feature'])
        mk = f'META|{e}|{ck}'
        meta[mk]['edge_homophily'].append(r['edge_homophily'])
        meta[mk]['edge_homophily_african'].append(r['edge_homophily_african'])
        for kk, vv in r.get('degree', {}).items(): meta[mk]['deg_' + kk].append(vv)
        for kk, vv in r.get('rel_homophily', {}).items(): meta[mk]['relhom_' + kk].append(vv)

cells = {k: {m: ci(list(v.values())) for m, v in d.items()} for k, d in raw.items()}
cells.update({k: {m: ci(v) for m, v in d.items()} for k, d in meta.items()})
for k, v in masked.items(): cells[k]['masked_feature'] = v
if os.path.exists(os.path.join(D, 'structure.json')):          # from structure.py
    for n, d in json.load(open(os.path.join(D, 'structure.json'))).items():
        cells[f'META|structure|n={n}'] = {m: ci(v) for m, v in d.items()}
if os.path.exists(os.path.join(D, 'rev_realnet_describe.json')):   # from realnet.py: the full GLEIF network
    cells['META|realnet|describe'] = {m: [v, 0.0, 1] for m, v in json.load(open(os.path.join(D, 'rev_realnet_describe.json'))).items()}
if os.path.exists(os.path.join(D, 'realnet_structure.json')):     # from realnet.py --structure: the sampled networks
    cells['META|realnet|structure'] = {m: [v, 0.0, 1] for m, v in json.load(open(os.path.join(D, 'realnet_structure.json'))).items()}


def paired(ka, kb, metric='penalty'):
    a, b = raw.get(ka, {}).get(metric, {}), raw.get(kb, {}).get(metric, {})
    sd = sorted(set(a) & set(b))
    if len(sd) < 2: return None
    x = np.array([a[s] for s in sd]); y = np.array([b[s] for s in sd]); d = x - y
    nz = d[d != 0]
    return dict(n=len(sd), diff=float(d.mean()), diff_ci=float(1.96 * d.std(ddof=1) / np.sqrt(len(d))),
                positive=int((d > 0).sum()), t=float(stats.ttest_rel(x, y).statistic), p=float(stats.ttest_rel(x, y).pvalue),
                sign_p=float(stats.binomtest(int((nz > 0).sum()), len(nz)).pvalue) if len(nz) else 1.0)


tests = {}
HS = [0.0, 0.25, 0.5, 0.75, 0.9]
GNNS = ['AggMLP', 'GCN', 'GraphSAGE', 'GAT']
for fb in (0.0, 0.5, 1.0):
    for m in GNNS:
        tests[f'main|fb={fb}|{m}|vsMLP'] = paired(f'main|fb={fb}|h=0.9|unaware|{m}', f'main|fb={fb}|h=0.9|unaware|MLP')
        xs, ys = [], []
        for h in HS:
            eh = np.mean(meta[f'META|main|fb={fb}|h={h}']['edge_homophily'])
            for v in raw.get(f'main|fb={fb}|h={h}|unaware|{m}', {}).get('penalty', {}).values(): xs.append(eh); ys.append(v)
        if xs:
            rho = stats.spearmanr(xs, ys); tests[f'main|fb={fb}|{m}|trend'] = dict(rho=float(rho.statistic), p=float(rho.pvalue), n=len(xs))
        # cross-group relinking against the same-group control (per run)
        for tag in ('afr', 'non'):
            k = f'main|fb={fb}|h=0.9|unaware|{m}'
            if 'rewire_net_' + tag in raw.get(k, {}):
                v = np.array(list(raw[k]['rewire_net_' + tag].values()))
                tests[f'main|fb={fb}|{m}|rewire_net_{tag}'] = dict(n=len(v), mean=float(v.mean()), t_p=float(stats.ttest_1samp(v, 0).pvalue),
                                                                    sign_p=float(stats.binomtest(int((v > 0).sum()), len(v)).pvalue))
# mitigations against the unmitigated model, same runs
for k in list(raw):
    p = k.split('|')
    if p[0] == 'mitigation' and p[-2] not in ('unaware', 'aware'):
        tests[k + '|vsUnaware'] = paired(k, '|'.join(p[:-2] + ['unaware', p[-1]]))
# placebos against the reference, same runs and models; and each GNN against the MLP within a variant
for k in list(raw):
    p = k.split('|')
    if p[0] == 'placebo' and p[3] == 'unaware':
        if p[2] != 'reference':
            tests[k + '|vsReference'] = paired(k, '|'.join(p[:2] + ['reference'] + p[3:]))
        if p[-1] != 'MLP':
            tests[k + '|vsMLP'] = paired(k, '|'.join(p[:-1] + ['MLP']))
# real network (GLEIF): each model against the MLP, settings against the reference, neutralised against unaware
for k in list(raw):
    p = k.split('|')
    if p[0] != 'realnet': continue
    if p[2] == 'unaware':
        if p[-1] != 'MLP': tests[k + '|vsMLP'] = paired(k, '|'.join(p[:-1] + ['MLP']))
        if p[1] != 'reference': tests[k + '|vsReference'] = paired(k, '|'.join(['realnet', 'reference'] + p[2:]))
        for tag in ('afr', 'non'):
            if 'rewire_net_' + tag in raw[k]:
                v = np.array(list(raw[k]['rewire_net_' + tag].values()))
                tests[k + '|rewire_net_' + tag] = dict(n=len(v), mean=float(v.mean()), t_p=float(stats.ttest_1samp(v, 0).pvalue),
                                                       sign_p=float(stats.binomtest(int((v > 0).sum()), len(v)).pvalue))
    if p[2] == 'aware-then-neutral':
        tests[k + '|vsUnaware'] = paired(k, '|'.join(p[:2] + ['unaware', p[-1]]))
# population size: Spearman of penalty learned on n, by proxy strength and model
for fb in (0.0, 0.5):
    for m in ['MLP'] + GNNS:
        xs, ys = [], []
        for n in (1000, 2000, 4000, 8000):
            for v in raw.get(f'nsize|fb={fb}|n={n}|unaware|{m}', {}).get('penalty', {}).values(): xs.append(n); ys.append(v)
        if xs:
            rho = stats.spearmanr(xs, ys); tests[f'nsize|fb={fb}|{m}|trend'] = dict(rho=float(rho.statistic), p=float(rho.pvalue), n=len(xs))
# form: neutralised vs unaware
for pf in ('sector', 'nonlinear'):
    for m in ['MLP'] + GNNS:
        t = paired(f'form|form={pf}|h=0.9|aware-then-neutral|{m}', f'form|form={pf}|h=0.9|unaware|{m}')
        if t: tests[f'form|{pf}|{m}|neutral_vs_unaware'] = t

json.dump({'cells': cells, 'tests': {k: v for k, v in tests.items() if v}}, open(os.path.join(D, 'stats.json'), 'w'), indent=1)
if __name__ == '__main__':
    for k in sorted(cells):
        v = cells[k]
        if k.startswith('META'): print(k, {m: round(x[0], 3) for m, x in v.items()})
        elif 'penalty' in v:
            print(f"{k:72} pen {v['penalty'][0]:6.1f} ±{v['penalty'][1]:5.1f} n={v['penalty'][2]:2d}  rmse {v['rmse_true'][0]:.2f}  auc {v['probe_auc'][0]:.2f}"
                  + (f"  rw {v['rewire_gain_afr'][0]:+.1f}/{v['rewire_same_afr'][0]:+.1f} non {v['rewire_gain_non'][0]:+.1f}/{v['rewire_same_non'][0]:+.1f}" if 'rewire_gain_afr' in v else ''))
