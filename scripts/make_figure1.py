import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.2, 'mathtext.fontset': 'dejavusans'})
W, H = 7.0, 5.0
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')

TEAL = '#21798E'; FILL_IN = '#EEF5F6'; FILL_G = '#E8F1FB'; FILL_T = '#F3ECF8'; FILL_F = '#FFF6E5'; FILL_O = '#EAF6EC'
EDGE_G = '#2F6DB5'; EDGE_T = '#7B4BA6'; EDGE_F = '#C58A12'; EDGE_O = '#2E8B57'

def box(x, y, w, h, title, lines, fc, ec, tsize=8.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.06', fc=fc, ec=ec, lw=1.2))
    n = len(lines)
    ty = y + h - 0.2
    ax.text(x + w / 2, ty, title, ha='center', va='center', fontsize=tsize, fontweight='bold', color='#1b2628')
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, ty - 0.24 * (i + 1) - 0.02, ln, ha='center', va='center', fontsize=7.8, color='#22313a')

def arrow(x1, y1, x2, y2, style='-|>', ls='-', color='#3a4a4f'):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=11, lw=1.1, color=color, linestyle=ls,
                                 shrinkA=0, shrinkB=0))

# 1 input
box(1.1, 4.1, 4.8, 0.82, 'Input window: 60 days \u00d7 40 features',
    ['Technical, volatility, macro-financial (SPY, QQQ, VIX, DXY) and calendar features',
     'Scaling parameters estimated on the training set only'], FILL_IN, TEAL)
box(0.35, 2.42, 3.0, 1.3, 'BiGRU branch',
    ['2 layers, 64 units per direction',
     'Reads the 60 days forward and backward',
     'Output: final forward + backward states',
     r'$h_{\mathrm{GRU}} \in \mathbb{R}^{128}$'], FILL_G, EDGE_G)
box(3.65, 2.42, 3.0, 1.3, 'Transformer branch',
    ['Linear 40\u219264 + sinusoidal positional encoding',
     '2 encoder blocks, 4 heads, FFN 128, pre-LN',
     'Output: mean over the 60 positions',
     r'$h_{\mathrm{Trans}} \in \mathbb{R}^{64}$'], FILL_T, EDGE_T)
arrow(2.6, 4.1, 1.85, 3.72); arrow(4.4, 4.1, 5.15, 3.72)
ax.text(3.5, 3.93, 'same window, in parallel', ha='center', va='center', fontsize=7.4, style='italic', color='#4a5a60')
box(1.05, 1.36, 4.9, 0.8, 'Concatenation and residual fusion block',
    [r'$h=[h_{\mathrm{GRU}};\,h_{\mathrm{Trans}}]\in\mathbb{R}^{192}$',
     'Linear 192\u219264, GELU, dropout  +  skip Linear 192\u219264, then LayerNorm'], FILL_F, EDGE_F, tsize=8.6)
arrow(1.85, 2.42, 2.6, 2.16); arrow(5.15, 2.42, 4.4, 2.16)
box(0.35, 0.08, 2.9, 1.02, 'Output head',
    ['Linear 64\u21921: standardized log-return',
     'Inverse scaling, clip to \u00b115% per day',
     r'next-day return $\hat{r}_t$'], FILL_O, EDGE_O)
box(3.75, 0.08, 2.9, 1.02, 'Walk-forward price (one step ahead)',
    [r'$\hat{P}_t = P_{t-1}^{\mathrm{obs}} \cdot \exp(\hat{r}_t)$',
     r'$P_{t-1}^{\mathrm{obs}}$: observed close of day $t-1$,',
     'never a previous prediction'], FILL_O, EDGE_O)
arrow(2.6, 1.36, 1.8, 1.1)
arrow(3.25, 0.55, 3.75, 0.55)

fig.savefig('figures/figure1_architecture.png', dpi=600)
print('ok')
