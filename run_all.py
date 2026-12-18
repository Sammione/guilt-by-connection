"""Run every experiment in the paper in parallel and write results/*.jsonl.

    python run_all.py --workers 4            # everything (about 1 hour 50 minutes on 4 CPU cores)
    python run_all.py --only main,placebo    # a subset

Each job is one (experiment, setting, seed); results are identical to running gbc.py / gbc2.py sequentially,
because every run seeds its own random streams.
"""
import argparse, json, os, time
from multiprocessing import Pool

MAIN_SEEDS = {0.5: 30, 0.0: 10, 1.0: 10}           # main grid: runs per setting, by proxy strength
HS = (0.0, 0.25, 0.5, 0.75, 0.9)
COST = {'relations': 800, 'mitigation': 90, 'nsize': 40, 'main': 26, 'network': 30, 'placebo': 15,
        'inductive': 20, 'form': 20, 'delta': 15}


def jobs():
    from gbc2 import EXPERIMENTS, DEFAULT_SEEDS
    J = []
    for fb, ns in MAIN_SEEDS.items():
        for h in HS:
            for sd in range(ns): J.append(('main', dict(n=2000, h=h, delta=0.5, feat_bias=fb), sd))
    for name, cfgs in EXPERIMENTS.items():
        for cfg in cfgs:
            for sd in range(DEFAULT_SEEDS.get(name, 10)): J.append((name, cfg, sd))
    def cost(j):
        c = COST[j[0]]
        return c * (j[1]['n'] / 2000) ** 1.3 if j[0] == 'nsize' else c
    return sorted(J, key=cost, reverse=True)


def work(job):
    import torch; torch.set_num_threads(1)
    name, cfg, sd = job; t = time.time()
    if name == 'main':
        from gbc import one_run
        res = [one_run(cfg, sd, do_rewire=True, neutral=True)]; res[0]['exp'] = 'main'
    else:
        from gbc2 import run_one
        res = run_one(name, cfg, sd)
    for r in res: r['secs'] = round(time.time() - t, 1)
    return name, res


def out_file(name, res):
    if name == 'main':
        fb = res['cfg']['feat_bias']
        return {0.5: 'res_fb05.jsonl', 0.0: 'res_fb0.jsonl', 1.0: 'res_fb1.jsonl'}[fb]
    return f'rev_{name}.jsonl'


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--only', default=''); ap.add_argument('--outdir', default='results')
    a = ap.parse_args()
    J = jobs()
    if a.only: J = [j for j in J if j[0] in a.only.split(',')]
    os.makedirs(a.outdir, exist_ok=True)
    t0 = time.time(); done = 0
    with Pool(a.workers) as pool:
        for name, res in pool.imap_unordered(work, J):
            for r in res:
                with open(os.path.join(a.outdir, out_file(name, r)), 'a') as f: f.write(json.dumps(r) + '\n')
            done += 1
            print(f'{done}/{len(J)} {name} seed={res[0]["seed"]} {res[0]["secs"]}s  elapsed {time.time() - t0:.0f}s', flush=True)
    # sort each file so that line order does not depend on scheduling
    for fn in os.listdir(a.outdir):
        if fn.endswith('.jsonl'):
            p = os.path.join(a.outdir, fn); L = [json.loads(l) for l in open(p)]
            L.sort(key=lambda r: (json.dumps(r['cfg'], sort_keys=True), r.get('variant', ''), r['seed']))
            with open(p, 'w') as f:
                for r in L: f.write(json.dumps(r) + '\n')
