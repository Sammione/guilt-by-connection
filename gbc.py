"""Guilt by Connection (v3): do GNNs re-learn a country penalty through company links when country is removed?

Core library and main grid. Plain-PyTorch GCN, GraphSAGE, relation-aware GraphSAGE and GAT (no torch_geometric),
plus two network-free references: a plain MLP and an MLP on precomputed neighbour averages (AggMLP).

One network generator is used for every experiment (main grid and revision experiments alike).
Run the main grid with, for example:
    python gbc.py --feat_bias 0.5 --seeds 30 --out res_fb05.jsonl
"""
import json, argparse, time
import warnings; warnings.filterwarnings('ignore')
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

REGIONS = ['Africa', 'Europe', 'Asia', 'Latin America', 'North America']
REGION_P = [0.30, 0.25, 0.25, 0.12, 0.08]
REF_PENALTY = 0.5          # main-condition penalty (SD units); used to express gaps when the label penalty is zero
N_REWIRE = 60              # firms per group per run for the per-firm rewiring test


# ---------------------------------------------------------------- data
def make_graph(n=2000, h=0.5, deg=10, delta=0.5, feat_bias=0.5, seed=0, n_sector=8,
               penalty_form='fixed', net='basic', weighted=False, directed=False, relations=None,
               group='region', centre=False):
    """Simulated firms, ratings and network.

    h: probability that a partner is drawn from the firm's own region (0 = links ignore region).
    delta: mean label penalty on the sensitive group, in SD units of true ESG quality.
    feat_bias: shift of a proxy feature for the sensitive group, in SD units; the proxy has no effect on true quality.
    penalty_form: 'fixed' (delta for every firm in the group), 'sector' (varies by sector, mean delta) or
        'nonlinear' (larger for better firms, mean delta).
    net: 'basic' (each firm draws deg//2 distinct partners) or 'realistic' (heavy-tailed partner counts,
        size-driven hubs, 10% multinationals that link mostly across regions).
    relations: dict name -> (partners per firm, within-region draw probability); overrides h and deg.
    group: 'region' (sensitive group = African firms) or 'shuffled' (placebo: a random 30% of firms, unrelated
        to region, carry the penalty and the proxy shift; links still cluster by region).
    centre: diagnostic; centre every input feature within each region, which removes region-level feature means.
    """
    rng = np.random.default_rng(seed)
    region = rng.choice(len(REGIONS), n, p=REGION_P)
    african = (region == 0).astype(np.float32)
    s = african.copy()
    if group == 'shuffled':                                       # separate stream: firms and network stay identical
        s = np.random.default_rng(seed + 50_000).permutation(african).astype(np.float32)
    elif group != 'region':
        raise ValueError(group)
    sector = rng.integers(0, n_sector, n)
    cont = rng.normal(size=(n, 6)).astype(np.float32)            # size, emissions int., disclosure, governance, controversy, proxy
    cont[:, 5] += feat_bias * (s - s.mean())                     # proxy: e.g. listing venue / reporting standard
    w = np.array([0.3, -0.6, 0.7, 0.5, -0.4, 0.0], np.float32)
    sector_eff = rng.normal(0, 0.4, n_sector).astype(np.float32)
    q = cont @ w + sector_eff[sector] + rng.normal(0, 0.3, n)
    q = ((q - q.mean()) / q.std()).astype(np.float32)            # true ESG quality, no country effect
    if penalty_form == 'fixed':
        pen = delta * s
    elif penalty_form == 'sector':
        sec_mult = np.linspace(0.2, 1.8, n_sector)[rng.permutation(n_sector)]      # mean 1.0
        pen = delta * sec_mult[sector] * s
    elif penalty_form == 'nonlinear':
        mult = 2.0 / (1.0 + np.exp(-1.5 * q))                                       # 0..2, larger for better firms
        mult = mult / mult[s == 1].mean()
        pen = delta * mult * s
    else:
        raise ValueError(penalty_form)
    y = (q - pen + rng.normal(0, 0.25, n)).astype(np.float32)   # historical rating with a group penalty
    # ---- links: each partner is drawn from the firm's own region with probability h, otherwise from all firms.
    # Partners are distinct, so degree does not depend on region size (no degree leak).
    by_region = [np.where(region == r)[0] for r in range(len(REGIONS))]
    src, dst, etype, wts = [], [], [], []
    multinational = np.zeros(n, bool)
    rel_items = [('link', deg // 2, h)] if relations is None else [(k, v[0], v[1]) for k, v in relations.items()]
    if net == 'realistic':
        size = cont[:, 0]
        multinational = size >= np.quantile(size, 0.90)           # largest 10% operate across regions
        attract = np.exp(0.9 * size)                               # bigger firms attract more partners (hubs)
        attract[multinational] *= 2.0
        cdf_all = np.cumsum(attract / attract.sum())
        cdf_reg = [np.cumsum(attract[b] / attract[b].sum()) for b in by_region]
    elif net != 'basic':
        raise ValueError(net)
    for t, (rname, k, hh) in enumerate(rel_items):
        ks = (np.clip(np.round(rng.lognormal(np.log(k) - 0.3, 0.8, n)), 1, 60).astype(int) if net == 'realistic'
              else np.full(n, k))
        for i in range(n):
            h_i = hh * (0.3 if multinational[i] else 1.0)
            picks, tries = set(), 0
            while len(picks) < ks[i] and tries < 50 * ks[i]:
                tries += 1
                pool = by_region[region[i]] if rng.random() < h_i else None
                if net == 'realistic':                             # preferential attachment to large firms
                    if pool is None: j = int(min(np.searchsorted(cdf_all, rng.random()), n - 1))
                    else:
                        c = cdf_reg[region[i]]; j = int(pool[min(np.searchsorted(c, rng.random()), len(pool) - 1)])
                else:
                    j = int(rng.choice(pool)) if pool is not None else int(rng.integers(n))
                if j != i: picks.add(j)
            for j in picks:
                wt = float(rng.lognormal(0, 0.75)) if weighted else 1.0
                src.append(i); dst.append(j); etype.append(t); wts.append(wt)    # i draws j: j is i's partner
                if not directed:
                    src.append(j); dst.append(i); etype.append(t); wts.append(wt)
    ei = np.array([src, dst]); et = np.array(etype); ww = np.array(wts, np.float32)
    key = ei[0].astype(np.int64) * n * 8 + ei[1] * 8 + et        # merge duplicate (src, dst, type) edges
    _, idx = np.unique(key, return_index=True)
    ei, et, ww = ei[:, idx], et[idx], ww[idx]
    x = np.concatenate([np.eye(n_sector, dtype=np.float32)[sector], cont], 1)
    if centre:
        for r in range(len(REGIONS)):
            b = by_region[r]; x[b] -= x[b].mean(0)
    return dict(x=x, s=s, african=african, q=q, y=y, pen=pen.astype(np.float32), region=region, sector=sector,
                edge_index=ei, etype=et, weight=ww, directed=directed, rel_names=[r[0] for r in rel_items],
                multinational=multinational)


def homophily(ei, s):
    return float((s[ei[0]] == s[ei[1]]).mean()) if ei.shape[1] else float('nan')


# ---------------------------------------------------------------- graph operators (weighted, direction-aware)
def ops(ei_np, n, w_np=None, et_np=None, n_rel=1):
    """Edge (i, j) means firm i receives information from firm j. Undirected graphs store both directions."""
    ei = torch.tensor(ei_np, dtype=torch.long)
    w = torch.ones(ei.shape[1]) if w_np is None else torch.tensor(w_np, dtype=torch.float32)
    loop = torch.arange(n)
    row = torch.cat([ei[0], loop]); col = torch.cat([ei[1], loop]); ww = torch.cat([w, torch.ones(n)])
    d = torch.zeros(n).index_add_(0, row, ww)
    A = torch.sparse_coo_tensor(torch.stack([row, col]), d[row].rsqrt() * d[col].rsqrt() * ww, (n, n)).coalesce()

    def wmean(mask=None):
        e = ei if mask is None else ei[:, mask]; ws = w if mask is None else w[mask]
        dd = torch.zeros(n).index_add_(0, e[0], ws)
        return torch.sparse_coo_tensor(e, ws / dd.clamp(min=1e-9)[e[0]], (n, n)).coalesce()
    g = {'ei': ei.flip(0), 'gcn': A, 'mean': wmean()}           # GAT aggregates at ei[1], so flip to match
    if et_np is not None and n_rel > 1:
        et = torch.tensor(et_np); g['rel'] = [wmean(et == r) for r in range(n_rel)]
    return g


def graph_ops(d):
    return ops(d['edge_index'], len(d['s']), d['weight'], d['etype'], len(d['rel_names']))


# ---------------------------------------------------------------- models
class MLP(nn.Module):
    def __init__(s, d, h=32):
        super().__init__(); s.l1 = nn.Linear(d, h); s.l2 = nn.Linear(h, h); s.out = nn.Linear(h, 1)
    def embed(s, x, g): return F.relu(s.l2(F.relu(s.l1(x))))
    def forward(s, x, g): return s.out(s.embed(x, g)).squeeze(-1)


class AggMLP(MLP):
    """Network-free learner on precomputed neighbour averages [x, Mx, M(Mx)] (SGC/SIGN-style features).
    Same two-hop reach as the GNNs, but no message passing is learned: isolates the effect of averaging itself."""
    def __init__(s, d, h=32): super().__init__(3 * d, h)
    def embed(s, x, g):
        M = g['mean']; m1 = torch.sparse.mm(M, x); m2 = torch.sparse.mm(M, m1)
        return super().embed(torch.cat([x, m1, m2], 1), g)


class GCN(nn.Module):
    def __init__(s, d, h=32):
        super().__init__(); s.l1 = nn.Linear(d, h); s.l2 = nn.Linear(h, h); s.out = nn.Linear(h, 1)
    def embed(s, x, g):
        A = g['gcn']; z = F.relu(torch.sparse.mm(A, s.l1(x))); return F.relu(torch.sparse.mm(A, s.l2(z)))
    def forward(s, x, g): return s.out(s.embed(x, g)).squeeze(-1)


class SAGE(nn.Module):
    def __init__(s, d, h=32):
        super().__init__()
        s.s1, s.n1, s.s2, s.n2 = nn.Linear(d, h), nn.Linear(d, h, bias=False), nn.Linear(h, h), nn.Linear(h, h, bias=False)
        s.out = nn.Linear(h, 1)
    def embed(s, x, g):
        M = g['mean']; z = F.relu(s.s1(x) + s.n1(torch.sparse.mm(M, x)))
        return F.relu(s.s2(z) + s.n2(torch.sparse.mm(M, z)))
    def forward(s, x, g): return s.out(s.embed(x, g)).squeeze(-1)


class RSAGE(nn.Module):
    """Relation-aware GraphSAGE: a separate neighbour weight matrix for each relationship type."""
    def __init__(s, d, h=32, n_rel=4):
        super().__init__()
        s.s1, s.s2 = nn.Linear(d, h), nn.Linear(h, h)
        s.n1 = nn.ModuleList([nn.Linear(d, h, bias=False) for _ in range(n_rel)])
        s.n2 = nn.ModuleList([nn.Linear(h, h, bias=False) for _ in range(n_rel)])
        s.out = nn.Linear(h, 1)
    def embed(s, x, g):
        z = s.s1(x)
        for M, L in zip(g['rel'], s.n1): z = z + L(torch.sparse.mm(M, x))
        z = F.relu(z); z2 = s.s2(z)
        for M, L in zip(g['rel'], s.n2): z2 = z2 + L(torch.sparse.mm(M, z))
        return F.relu(z2)
    def forward(s, x, g): return s.out(s.embed(x, g)).squeeze(-1)


class GATLayer(nn.Module):
    def __init__(s, d, h, heads=4):
        super().__init__(); s.h, s.k = h // heads, heads
        s.W = nn.Linear(d, h, bias=False)
        s.a_src = nn.Parameter(torch.randn(heads, s.h) * 0.1); s.a_dst = nn.Parameter(torch.randn(heads, s.h) * 0.1)
    def forward(s, x, ei):
        n = x.shape[0]; loop = torch.arange(n)
        src = torch.cat([ei[0], loop]); dst = torch.cat([ei[1], loop])
        z = s.W(x).view(n, s.k, s.h)
        e = F.leaky_relu((z[src] * s.a_src).sum(-1) + (z[dst] * s.a_dst).sum(-1), 0.2)   # [E, k]
        e = e - torch.zeros(n, s.k).index_reduce_(0, dst, e, 'amax', include_self=False)[dst]
        a = e.exp(); a = a / torch.zeros(n, s.k).index_add_(0, dst, a)[dst]
        out = torch.zeros(n, s.k, s.h).index_add_(0, dst, a.unsqueeze(-1) * z[src])
        return out.reshape(n, -1)


class GAT(nn.Module):
    def __init__(s, d, h=32):
        super().__init__(); s.g1 = GATLayer(d, h); s.g2 = GATLayer(h, h); s.out = nn.Linear(h, 1)
    def embed(s, x, g): z = F.elu(s.g1(x, g['ei'])); return F.elu(s.g2(z, g['ei']))
    def forward(s, x, g): return s.out(s.embed(x, g)).squeeze(-1)


MODELS = {'MLP': MLP, 'AggMLP': AggMLP, 'GCN': GCN, 'GraphSAGE': SAGE, 'GAT': GAT, 'R-GraphSAGE': RSAGE}
GRAPH_FREE = ('MLP',)                                            # models whose predictions ignore the network


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam): ctx.lam = lam; return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return -ctx.lam * g, None


# ---------------------------------------------------------------- training
def split(n, seed):
    p = np.random.default_rng(seed + 999).permutation(n)
    return p[:int(.6 * n)], p[int(.6 * n):int(.8 * n)], p[int(.8 * n):]


def train(name, X, y, g, tr, va, seed, epochs=300, lr=0.01, wd=5e-4, patience=30, adv=None, s=None,
          edge_drop=None, n_rel=4):
    """adv: weight of an adversary that tries to predict the group from the representation (gradient reversal);
    it sees training firms only. edge_drop: callable(rng) -> graph ops for one epoch (FairDrop-style)."""
    torch.manual_seed(seed)
    m = MODELS[name](X.shape[1], n_rel=n_rel) if name == 'R-GraphSAGE' else MODELS[name](X.shape[1])
    params = list(m.parameters())
    if adv:
        A = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1)); params += list(A.parameters())
        st = torch.tensor(s)
    opt = torch.optim.Adam(params, lr=lr, weight_decay=wd)
    best, best_state, bad = 1e9, None, 0
    rng = np.random.default_rng(seed + 31)
    for ep in range(epochs):
        m.train(); opt.zero_grad()
        g_ep = edge_drop(rng) if edge_drop else g
        if adv:
            Z = m.embed(X, g_ep); pred = m.out(Z).squeeze(-1)
            la = F.binary_cross_entropy_with_logits(A(GradReverse.apply(Z[tr], adv)).squeeze(-1), st[tr])
            loss = F.mse_loss(pred[tr], y[tr]) + la
        else:
            loss = F.mse_loss(m(X, g_ep)[tr], y[tr])
        loss.backward(); opt.step()
        m.eval()
        with torch.no_grad(): v = F.mse_loss(m(X, g)[va], y[va]).item()
        if v < best - 1e-5: best, bad, best_state = v, 0, {k: t.clone() for k, t in m.state_dict().items()}
        else:
            bad += 1
            if bad > patience: break
    m.load_state_dict(best_state); m.eval(); return m


# ---------------------------------------------------------------- measures
def pen_scale(d, idx):
    """Denominator for penalty percentages: mean label penalty on the group's firms in idx (REF_PENALTY if zero)."""
    p = float(d['pen'][idx][d['s'][idx] == 1].mean())
    return p if p > 1e-9 else REF_PENALTY


def gap(pred, d, idx):
    """Mean residual (prediction - true quality) of the other firms minus that of the group's firms (SD units)."""
    r = pred[idx] - d['q'][idx]; a = d['s'][idx] == 1
    return float(r[~a].mean() - r[a].mean())


def penalty_pct(pred, d, idx): return 100 * gap(pred, d, idx) / pen_scale(d, idx)
def rmse(pred, d, idx): return float(np.sqrt(((pred[idx] - d['q'][idx]) ** 2).mean()))


def probe_auc(Z, s, tr, te, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    clf = LogisticRegression(max_iter=2000).fit(Z[tr], s[tr])
    return float(roc_auc_score(s[te], clf.predict_proba(Z[te])[:, 1]))


def rewire_one(d, i, pool, rng):
    """Counterfactual graph G'_i: replace firm i's own links with links to firms drawn at random from `pool`.
    Only firm i's links change. The number of links, their direction, weights and relationship types are kept:
    in an undirected network both directions of each link are replaced; in a directed network the links
    through which i receives information (the partners i chose) are replaced and links others chose to i stay."""
    ei, w, et = d['edge_index'], d['weight'], d['etype']
    own = ei[0] == i
    if not d['directed']: own = own | (ei[1] == i)
    out_i = (ei[0] == i)                                          # i's partner list (one entry per link)
    k = int(out_i.sum())
    cand = pool[pool != i]
    new = rng.choice(cand, k, replace=False)
    ww, tt = w[out_i], et[out_i]
    ns, nd, nw, nt = [np.full(k, i)], [new], [ww], [tt]
    if not d['directed']:
        ns.append(new); nd.append(np.full(k, i)); nw.append(ww); nt.append(tt)
    keep = ~own
    e2 = np.concatenate([ei[:, keep], np.stack([np.concatenate(ns), np.concatenate(nd)])], 1)
    return e2, np.concatenate([w[keep]] + nw), np.concatenate([et[keep]] + nt)


def rewiring(models, X, d, p_base, te, seed, n_firms=N_REWIRE):
    """Per-firm rewiring on a random sample of test firms in each group. For each firm, relinks it (i) to random
    firms of the other group and (ii), as a control, to random firms of its own group; reports the mean change
    in that firm's prediction as % of the penalty. The control captures the effect of relinking as such
    (random partners, a graph the model has not seen); cross minus control is the effect of the partners' group."""
    s = d['s']; n = len(s); rng = np.random.default_rng(seed + 7); sc = pen_scale(d, te)
    pools = {0: np.where(s == 0)[0], 1: np.where(s == 1)[0]}
    out = {m: {} for m in models}
    for grp, tag in ((1, 'afr'), (0, 'non')):
        firms = te[s[te] == grp]
        firms = rng.choice(firms, min(n_firms, len(firms)), replace=False)
        acc = {m: {'cross': [], 'same': []} for m in models}
        for i in firms:
            for kind, pool in (('cross', pools[1 - grp]), ('same', pools[grp])):
                e2, w2, t2 = rewire_one(d, i, pool, rng)
                g2 = ops(e2, n, w2, t2, len(d['rel_names']))
                with torch.no_grad():
                    for name, m in models.items():
                        acc[name][kind].append(float(m(X, g2)[i]) - p_base[name][i])
        for name in models:
            c, sm = np.mean(acc[name]['cross']) / sc * 100, np.mean(acc[name]['same']) / sc * 100
            out[name].update({f'rewire_gain_{tag}': float(c), f'rewire_same_{tag}': float(sm),
                              f'rewire_net_{tag}': float(c - sm)})
    return out


# ---------------------------------------------------------------- one run (shared by all experiments)
GRAPH_KEYS = ('n', 'h', 'deg', 'delta', 'feat_bias', 'penalty_form', 'net', 'weighted', 'directed', 'relations',
              'group', 'centre')


def one_run(cfg, seed, models=('MLP', 'AggMLP', 'GCN', 'GraphSAGE', 'GAT'), do_rewire=False, aware=True,
            neutral=False, mitigations=False, inductive=False):
    d = make_graph(seed=seed, **{k: v for k, v in cfg.items() if k in GRAPH_KEYS}); n = len(d['s'])
    n_rel = len(d['rel_names'])
    X = torch.tensor(d['x']); y = torch.tensor(d['y']); s = d['s']
    tr, va, te = split(n, seed); lab = np.concatenate([tr, va])
    g = graph_ops(d)
    out = {'cfg': dict(cfg), 'seed': seed, 'edge_homophily': homophily(d['edge_index'], s),
           'edge_homophily_african': homophily(d['edge_index'], d['african']),
           'n_edges': int(d['edge_index'].shape[1]), 'pen_scale': pen_scale(d, te), 'rows': []}
    if cfg.get('relations'):
        out['rel_homophily'] = {r: homophily(d['edge_index'][:, d['etype'] == t], s) for t, r in enumerate(d['rel_names'])}
    if cfg.get('net') == 'realistic':
        dg = np.bincount(d['edge_index'][0], minlength=n)
        out['degree'] = dict(mean=float(dg.mean()), p50=float(np.median(dg)), p99=float(np.quantile(dg, .99)), max=int(dg.max()))
    g_train = g
    if inductive:   # test firms and all their links are absent during training; prediction uses the full network
        te_set = np.zeros(n, bool); te_set[te] = True
        keep = ~(te_set[d['edge_index'][0]] | te_set[d['edge_index'][1]])
        g_train = ops(d['edge_index'][:, keep], n, d['weight'][keep], d['etype'][keep], n_rel)

    def fit_eval(name, Xin, setting, Xpred=None, **kw):
        m = train(name, Xin, y, g_train, tr, va, seed, n_rel=n_rel, **kw)
        Xp = Xin if Xpred is None else Xpred
        with torch.no_grad(): p = m(Xp, g).numpy(); Z = m.embed(Xp, g).numpy()
        row = dict(model=name, setting=setting, gap=gap(p, d, te), penalty=penalty_pct(p, d, te),
                   rmse_true=rmse(p, d, te), probe_auc=probe_auc(Z, s, lab, te, seed))
        return m, p, row

    trained, preds = {}, {}
    for name in models:
        m, p, row = fit_eval(name, X, 'unaware'); out['rows'].append(row)
        trained[name], preds[name] = m, p
    if do_rewire:
        rw_models = {k: v for k, v in trained.items() if k not in GRAPH_FREE}
        rw = rewiring(rw_models, X, d, preds, te, seed)
        for row in out['rows']:
            if row['model'] in rw: row.update(rw[row['model']])
    Xa = torch.cat([X, torch.tensor(s)[:, None]], 1); Xn = Xa.clone(); Xn[:, -1] = float(s.mean())
    if aware:
        _, _, row = fit_eval('MLP', Xa, 'aware'); out['rows'].append(row)
    if neutral or mitigations:
        for name in models:
            _, _, row = fit_eval(name, Xa, 'aware-then-neutral', Xpred=Xn); out['rows'].append(row)
    if mitigations:
        # (1) adversarial debiasing: an adversary on training firms tries to recover the group (FairGNN-style)
        for name in models:
            for lam, lb in ((1.0, 'adversarial'), (5.0, 'adversarial (strong)')):
                _, _, row = fit_eval(name, X, lb, adv=lam, s=s); out['rows'].append(row)
        # (2) feature masking (FairVGNN-style): drop the feature most correlated with the group among those whose
        # correlation is significant on labelled firms (Bonferroni, p < 0.05 / #features); mask nothing otherwise.
        from scipy.stats import pearsonr
        nf = d['x'].shape[1]; cands = []
        for j in range(nf):
            col = d['x'][lab, j]
            if col.std() > 0:
                r, pv = pearsonr(col, s[lab])
                if pv < 0.05 / nf: cands.append((abs(r), j))
        mf = max(cands)[1] if cands else -1
        Xm = X[:, [j for j in range(nf) if j != mf]]
        for name in models:
            _, _, row = fit_eval(name, Xm, 'feature-masking'); row['masked_feature'] = int(mf); out['rows'].append(row)
        # (3) edge dropping (FairDrop-style): each training epoch, drop half of the within-group links among
        # labelled firms (the group of test firms is not used); prediction uses the full network.
        ei = d['edge_index']; isl = np.zeros(n, bool); isl[lab] = True
        droppable = (s[ei[0]] == s[ei[1]]) & isl[ei[0]] & isl[ei[1]]
        def dropper(rng_):
            keep = ~droppable | (rng_.random(ei.shape[1]) > 0.5)
            return ops(ei[:, keep], n, d['weight'][keep], d['etype'][keep], n_rel)
        for name in [m_ for m_ in models if m_ not in GRAPH_FREE]:
            _, _, row = fit_eval(name, X, 'edge-dropping', edge_drop=dropper); out['rows'].append(row)
    return out


if __name__ == '__main__':
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser(description='Main grid: proxy strength x within-region linking.')
    ap.add_argument('--out', default='results.jsonl'); ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--seed_start', type=int, default=0); ap.add_argument('--hs', default='0,0.25,0.5,0.75,0.9')
    ap.add_argument('--feat_bias', type=float, default=0.5); ap.add_argument('--delta', type=float, default=0.5)
    ap.add_argument('--n', type=int, default=2000)
    a = ap.parse_args()
    for h in map(float, a.hs.split(',')):
        for sd in range(a.seed_start, a.seed_start + a.seeds):
            t = time.time()
            r = one_run(dict(n=a.n, h=h, delta=a.delta, feat_bias=a.feat_bias), sd, do_rewire=True, neutral=True)
            r['exp'] = 'main'; r['secs'] = round(time.time() - t, 1)
            with open(a.out, 'a') as f: f.write(json.dumps(r) + '\n')
            print(h, sd, r['secs'], [(x['model'], x['setting'], round(x['penalty'], 1)) for x in r['rows']], flush=True)
