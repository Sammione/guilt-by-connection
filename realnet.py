"""Real-network test: the same experiment on real corporate-group links from GLEIF.

Topology and country are real; firm attributes, true quality and the rating penalty are simulated exactly as in
make_graph, so the penalty is known. Links are GLEIF Level 2 "directly consolidated by" relationships (child to
direct parent), treated as undirected. The data file is made by gleif_extract.py (public GLEIF golden copy).

Sample: every corporate group (connected component) that contains at least one African entity, plus randomly
drawn other groups until the sample reaches --n entities. A new sample of other groups is drawn in every run.

    python realnet.py --data gleif_network.npz --seeds 10 --workers 4 --out results/rev_realnet.jsonl
"""
import argparse, json, time
import numpy as np
import gbc

AFRICA = set(('DZ AO BJ BW BF BI CV CM CF TD KM CG CD CI DJ EG GQ ER SZ ET GA GM GH GN GW KE LS LR LY MG MW ML MR '
              'MU YT MA MZ NA NE NG RE RW SH ST SN SC SL SO ZA SS SD TZ TG TN UG EH ZM ZW').split())
_CACHE = {}


def load(path):
    if path not in _CACHE:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        z = np.load(path, allow_pickle=False)
        e = z['edges'].astype(np.int64); country = z['legal_country']; n = len(country)
        e = e[e[:, 0] != e[:, 1]]
        african = np.array([c in AFRICA for c in country])
        _, comp = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
        _CACHE[path] = dict(edges=e, african=african, comp=comp, country=country)
    return _CACHE[path]


def describe(path):
    """Summary of the full GLEIF network and of the African firms' links."""
    D = load(path); e, a, comp = D['edges'], D['african'], D['comp']
    sz = np.bincount(comp); afc = np.unique(comp[a])
    deg = np.bincount(e.ravel(), minlength=len(a))
    both = a[e[:, 0]] & a[e[:, 1]]; mixed = a[e[:, 0]] ^ a[e[:, 1]]
    same_country = float((D['country'][e[:, 0]] == D['country'][e[:, 1]]).mean())
    return dict(entities=int(len(a)), links=int(len(e)), groups=int(len(sz)), group_median=float(np.median(sz)),
                group_max=int(sz.max()), african=int(a.sum()), african_share=float(a.mean()),
                african_groups=int(len(afc)), entities_in_african_groups=int(sz[afc].sum()),
                african_share_in_african_groups=float(a[np.isin(comp, afc)].mean()),
                african_link_share_to_african=float(2 * both.sum() / (2 * both.sum() + mixed.sum())),
                same_country_links=same_country, deg_median=float(np.median(deg[deg > 0])),
                deg_p99=float(np.quantile(deg[deg > 0], .99)), deg_max=int(deg.max()))


def make_real_graph(data, n=25000, delta=0.5, feat_bias=0.5, seed=0, n_sector=8, penalty_form='fixed',
                    group='region', **_):
    D = load(data); rng = np.random.default_rng(seed)
    comp, af = D['comp'], D['african']
    afc = np.unique(comp[af]); others = np.setdiff1d(np.unique(comp), afc)
    sz = np.bincount(comp)
    chosen = list(afc); total = int(sz[afc].sum())
    for c in rng.permutation(others):
        if total >= n: break
        chosen.append(c); total += int(sz[c])
    keep = np.isin(comp, chosen); nodes = np.where(keep)[0]
    remap = -np.ones(len(comp), np.int64); remap[nodes] = np.arange(len(nodes)); nn_ = len(nodes)
    e = D['edges']; e = e[keep[e[:, 0]] & keep[e[:, 1]]]
    e = remap[e]
    ei = np.concatenate([e.T, e[:, ::-1].T], 1)
    key = ei[0] * nn_ + ei[1]; _, idx = np.unique(key, return_index=True); ei = ei[:, idx]
    african = af[nodes].astype(np.float32); s = african.copy()
    if group == 'shuffled':
        s = np.random.default_rng(seed + 50_000).permutation(african).astype(np.float32)
    elif group != 'region':
        raise ValueError(group)
    # attributes, true quality and ratings: identical to gbc.make_graph
    sector = rng.integers(0, n_sector, nn_)
    cont = rng.normal(size=(nn_, 6)).astype(np.float32)
    cont[:, 5] += feat_bias * (s - s.mean())
    w = np.array([0.3, -0.6, 0.7, 0.5, -0.4, 0.0], np.float32)
    sector_eff = rng.normal(0, 0.4, n_sector).astype(np.float32)
    q = cont @ w + sector_eff[sector] + rng.normal(0, 0.3, nn_)
    q = ((q - q.mean()) / q.std()).astype(np.float32)
    if penalty_form != 'fixed': raise ValueError(penalty_form)
    pen = delta * s
    y = (q - pen + rng.normal(0, 0.25, nn_)).astype(np.float32)
    x = np.concatenate([np.eye(n_sector, dtype=np.float32)[sector], cont], 1)
    return dict(x=x, s=s, african=african, q=q, y=y, pen=pen.astype(np.float32), region=african.astype(int),
                sector=sector, edge_index=ei, etype=np.zeros(ei.shape[1], int),
                weight=np.ones(ei.shape[1], np.float32), directed=False, rel_names=['link'],
                multinational=np.zeros(nn_, bool))


def structure(data, seeds=3, out='results/realnet_structure.json'):
    """Degree and neighbour mix of African firms in the sampled real networks (averaged over samples)."""
    acc = {}
    for seed in range(seeds):
        d = make_real_graph(data, seed=seed); ei, s = d['edge_index'], d['s']; n = len(s); a = s == 1
        deg = np.bincount(ei[0], minlength=n); afn = np.bincount(ei[0], weights=s[ei[1]], minlength=n)
        for k, v in dict(n=n, afr_share=s.mean(), afr_deg_mean=deg[a].mean(), afr_deg_median=np.median(deg[a]),
                         afr_nbr_afr_share=afn[a].sum() / deg[a].sum(), non_nbr_afr_share=afn[~a].sum() / deg[~a].sum(),
                         afr_any_afr_nbr=(afn[a] > 0).mean(), edge_h=gbc.homophily(ei, s)).items():
            acc.setdefault(k, []).append(float(v))
    for seed in range(seeds):                                   # the simulated network of the main condition, for comparison
        d = gbc.make_graph(h=0.9, seed=seed); ei, s = d['edge_index'], d['s']; n = len(s); a = s == 1
        deg = np.bincount(ei[0], minlength=n); afn = np.bincount(ei[0], weights=s[ei[1]], minlength=n)
        acc.setdefault('sim_afr_deg_mean', []).append(float(deg[a].mean()))
        acc.setdefault('sim_afr_nbr_afr_share', []).append(float(afn[a].sum() / deg[a].sum()))
    json.dump({k: float(np.mean(v)) for k, v in acc.items()}, open(out, 'w'), indent=1)


SETTINGS = [  # name, feat_bias, delta, group
    ('reference', 0.5, 0.5, 'region'), ('no proxy', 0.0, 0.5, 'region'),
    ('strong proxy', 1.0, 0.5, 'region'), ('shuffled group', 0.5, 0.5, 'shuffled'),
    ('zero penalty', 0.5, 0.0, 'region')]


def job(args):
    data, n, name, fb, dl, grp, seed = args
    import torch; torch.set_num_threads(1)
    gbc.make_graph = lambda seed=0, **kw: make_real_graph(data, seed=seed, **kw)
    t = time.time()
    r = gbc.one_run(dict(n=n, delta=dl, feat_bias=fb, group=grp), seed, do_rewire=True, neutral=True)
    r['exp'] = 'realnet'; r['setting_name'] = name; r['secs'] = round(time.time() - t, 1)
    return r


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='gleif_network.npz'); ap.add_argument('--n', type=int, default=25000)
    ap.add_argument('--seeds', type=int, default=10); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', default='results/rev_realnet.jsonl'); ap.add_argument('--only', default='')
    a = ap.parse_args()
    structure(a.data, out=a.out.replace('rev_realnet.jsonl', 'realnet_structure.json'))
    json.dump(describe(a.data), open(a.out.replace('.jsonl', '_describe.json'), 'w'), indent=1)
    jobs = [(a.data, a.n, nm, fb, dl, g, sd) for nm, fb, dl, g in SETTINGS for sd in range(a.seeds)
            if not a.only or nm in a.only.split(',')]
    from multiprocessing import Pool
    with Pool(a.workers) as p:
        for r in p.imap_unordered(job, jobs):
            with open(a.out, 'a') as f: f.write(json.dumps(r) + '\n')
            print(r['setting_name'], r['seed'], r['secs'],
                  [(x['model'], x['setting'], round(x['penalty'], 1)) for x in r['rows']], flush=True)
