"""Network structure by group: local clustering of African and other firms in the basic generator (h = 0.9).

African firms form the largest region (30% of firms), so their within-region partners are spread over more firms
and share fewer partners with each other. This gives the group a structural signature that needs no feature at all,
and it fades as the population grows. Used in Section 5.6 of the paper.

    python structure.py results        # writes results/structure.json (about a minute)
"""
import json, os, sys
import numpy as np
import scipy.sparse as sp
from gbc import make_graph


def clustering(d):
    n = len(d['s']); ei = d['edge_index']; keep = ei[0] != ei[1]
    A = sp.coo_matrix((np.ones(keep.sum()), (ei[0][keep], ei[1][keep])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(float)
    k = np.asarray(A.sum(1)).ravel(); tri = np.asarray((A @ A).multiply(A).sum(1)).ravel() / 2
    c = np.where(k > 1, 2 * tri / np.maximum(k * (k - 1), 1), 0.0)
    return c, k


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'results'; res = {}
    for n in (1000, 2000, 4000, 8000):
        r = {'clust_afr': [], 'clust_non': [], 'deg_afr': [], 'deg_non': []}
        for seed in range(10):
            d = make_graph(n=n, h=0.9, delta=0.5, feat_bias=0.0, seed=seed); c, k = clustering(d); s = d['s'] == 1
            r['clust_afr'].append(float(c[s].mean())); r['clust_non'].append(float(c[~s].mean()))
            r['deg_afr'].append(float(k[s].mean())); r['deg_non'].append(float(k[~s].mean()))
        res[n] = r; print(n, {a: round(float(np.mean(b)), 4) for a, b in r.items()})
    json.dump(res, open(os.path.join(out, 'structure.json'), 'w'), indent=1)
