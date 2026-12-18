"""Guilt by Connection (v3): revision experiments and controls.

Uses the same simulator, network generator, models and measures as the main grid (all in gbc.py):
penalty size and form, realistic (hub, multinational, weighted, directed) networks, typed relationships,
mitigation baselines, unseen (inductive) firms, and the v3 controls (placebos and population size).

Run one experiment sequentially:  python gbc2.py --exp delta --seeds 10
Run everything in parallel:       python run_all.py --workers 4
"""
import warnings; warnings.filterwarnings('ignore')
import json, argparse, time
import torch
from gbc import one_run

REL = {'ownership': (2, 0.95), 'supplier': (2, 0.50), 'lending': (2, 0.80), 'common investor': (2, 0.30)}
PLACEBO = {'reference': {}, 'zero penalty': dict(delta=0.0), 'shuffled group': dict(group='shuffled'),
           'region-centred features': dict(centre=True)}

EXPERIMENTS = {
    # penalty size
    'delta': [dict(n=2000, h=h, delta=dl, feat_bias=0.5) for dl in (0.25, 1.0) for h in (0.0, 0.5, 0.9)],
    # penalty form (v3: also train aware, predict neutral, to test the fix when the penalty is not a uniform shift)
    'form': [dict(n=2000, h=h, delta=0.5, feat_bias=0.5, penalty_form=pf) for pf in ('sector', 'nonlinear') for h in (0.0, 0.5, 0.9)],
    # realistic, weighted and directed networks
    'network': [dict(n=2000, h=h, delta=0.5, feat_bias=0.5, net='realistic', weighted=wt, directed=dr)
                for (wt, dr) in ((False, False), (True, False), (True, True)) for h in (0.0, 0.5, 0.9)],
    # typed relationships (illustrative within-region draw probabilities)
    'relations': [dict(n=2000, delta=0.5, feat_bias=0.5, relations=REL)],
    # mitigation comparison
    'mitigation': [dict(n=2000, h=h, delta=0.5, feat_bias=fb) for fb in (0.0, 0.5) for h in (0.5, 0.9)],
    # unseen firms
    'inductive': [dict(n=2000, h=h, delta=0.5, feat_bias=0.5) for h in (0.0, 0.5, 0.9)],
    # v3 controls at h = 0.9: reference, zero penalty, penalised group shuffled across regions, features centred by region
    'placebo': [dict(dict(n=2000, h=0.9, delta=0.5, feat_bias=fb, variant=v), **kw) for fb in (0.0, 0.5) for v, kw in PLACEBO.items()],
    # v3: population size (regional means estimated from more firms are closer to each other)
    'nsize': [dict(n=nn, h=0.9, delta=0.5, feat_bias=fb) for fb in (0.0, 0.5) for nn in (1000, 2000, 4000, 8000)],
}
DEFAULT_SEEDS = {'placebo': 20}


def run_one(name, cfg, sd):
    """Returns a list of result records for one experiment setting and seed."""
    if name == 'relations':
        rels = cfg['relations']; res = []
        r = one_run(cfg, sd, models=('MLP', 'GCN', 'GraphSAGE', 'GAT', 'R-GraphSAGE'), aware=True)
        r['variant'] = 'all relations'; res.append(r)
        for rel in rels:                                     # each relationship type alone, and each left out
            r1 = one_run(dict(cfg, relations={rel: rels[rel]}), sd, models=('GraphSAGE', 'GAT'), aware=False)
            r1['variant'] = f'only {rel}'; res.append(r1)
            r2 = one_run(dict(cfg, relations={k: v for k, v in rels.items() if k != rel}), sd, models=('GraphSAGE', 'GAT'), aware=False)
            r2['variant'] = f'without {rel}'; res.append(r2)
    elif name == 'mitigation':
        res = [one_run(cfg, sd, models=('MLP', 'GCN', 'GraphSAGE', 'GAT'), mitigations=True)]
    elif name == 'inductive':
        res = [one_run(cfg, sd, neutral=True, inductive=True)]; res[0]['cfg']['inductive'] = True
    elif name == 'form':
        res = [one_run(cfg, sd, neutral=True)]
    elif name == 'network':
        res = [one_run(cfg, sd, do_rewire=True)]
    elif name == 'nsize':
        res = [one_run(cfg, sd, aware=False)]
    else:                                                   # delta, placebo
        res = [one_run(cfg, sd)]
    for r in res: r['exp'] = name
    return res


def run_exp(name, seeds, out):
    for cfg in EXPERIMENTS[name]:
        for sd in seeds:
            t = time.time(); res = run_one(name, cfg, sd)
            with open(out, 'a') as f:
                for r in res: r['secs'] = round(time.time() - t, 1); f.write(json.dumps(r) + '\n')
            print(name, cfg.get('variant', ''), cfg.get('h'), sd, round(time.time() - t, 1), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser(); ap.add_argument('--exp', required=True, choices=list(EXPERIMENTS))
    ap.add_argument('--seeds', type=int); ap.add_argument('--seed_start', type=int, default=0); ap.add_argument('--out')
    a = ap.parse_args()
    n_seeds = a.seeds or DEFAULT_SEEDS.get(a.exp, 10)
    run_exp(a.exp, range(a.seed_start, a.seed_start + n_seeds), a.out or f'rev_{a.exp}.jsonl')
