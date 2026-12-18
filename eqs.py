"""Equation images used in the paper. Writes figures/eq/*.png."""
import os, sys
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['mathtext.fontset'] = 'stix'
OUT = os.path.join(sys.argv[1] if len(sys.argv) > 1 else 'figures', 'eq'); os.makedirs(OUT, exist_ok=True)
E = {
 'q': r'$q_i \;=\; \mathbf{w}^{\top}\mathbf{c}_i + \alpha_{k(i)} + \varepsilon_i, \qquad y_i \;=\; q_i - \pi_i + \eta_i$',
 'penforms': r'$\pi_i^{\mathrm{fixed}} = \delta\, s_i, \qquad \pi_i^{\mathrm{sector}} = \delta\, m_{k(i)}\, s_i, \qquad \pi_i^{\mathrm{nonlinear}} = \delta\, \frac{g(q_i)}{\overline{g}_{A}}\, s_i, \quad g(q) = \frac{2}{1+e^{-1.5q}}$',
 'proxy': r'$p_i \;\sim\; \mathcal{N}\,\left(\beta\,(s_i - \bar{s}),\; 1\right)$',
 'hom': r'$H \;=\; \frac{\left|\{(i,j) \in E : s_i = s_j\}\right|}{|E|}$',
 'gcn': r'$\mathbf{H}^{(l+1)} = \sigma\,\left(\tilde{\mathbf{D}}^{-1/2}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-1/2}\mathbf{H}^{(l)}\mathbf{W}^{(l)}\right), \qquad \mathbf{h}_i^{(l+1)} = \sigma\,\left(\mathbf{W}_1\mathbf{h}_i^{(l)} + \mathbf{W}_2 \frac{1}{|\mathcal{N}(i)|}\sum_{j \in \mathcal{N}(i)} \mathbf{h}_j^{(l)}\right)$',
 'agg': r'$\hat{y}_i \;=\; \mathrm{MLP}\left(\left[\,\mathbf{x}_i,\; (\mathbf{M}\mathbf{X})_i,\; (\mathbf{M}^2\mathbf{X})_i\,\right]\right), \qquad M_{ij} = \frac{1}{|\mathcal{N}(i)|}\;\; \mathrm{for}\;\; j \in \mathcal{N}(i)$',
 'pen2': r'$R \;=\; 100 \times \frac{\frac{1}{|T_0|}\sum_{i \in T_0} (\hat{y}_i - q_i) \;-\; \frac{1}{|T_1|}\sum_{i \in T_1} (\hat{y}_i - q_i)}{\frac{1}{|T_1|}\sum_{i \in T_1} \pi_i}$',
 'rw': r'$\Delta_i^{\mathrm{other}} \;=\; \hat{y}_i\left(\mathbf{X}, G_i^{\mathrm{other}}\right) - \hat{y}_i\left(\mathbf{X}, G\right), \qquad \Delta_i^{\mathrm{same}} \;=\; \hat{y}_i\left(\mathbf{X}, G_i^{\mathrm{same}}\right) - \hat{y}_i\left(\mathbf{X}, G\right), \qquad \Delta_i^{\mathrm{net}} = \Delta_i^{\mathrm{other}} - \Delta_i^{\mathrm{same}}$',
 'adv': r'$\min_{\theta}\;\max_{\phi}\;\; \frac{1}{|T|}\sum_{i \in T}\left(f_\theta(\mathbf{X},G)_i - y_i\right)^2 \;-\; \lambda\, \mathcal{L}_{\mathrm{BCE}}\,\left(a_\phi(\mathbf{z}_i),\, s_i\right)$',
}
for k, s in E.items():
    fig = plt.figure(figsize=(0.1, 0.1)); fig.text(0, 0, s, fontsize=15)
    fig.savefig(os.path.join(OUT, f'{k}.png'), dpi=300, bbox_inches='tight', pad_inches=0.04, facecolor='white'); plt.close(fig)
print('equations written to', OUT)
