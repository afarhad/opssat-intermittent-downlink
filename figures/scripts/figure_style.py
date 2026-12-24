"""Shared publication plotting rules; only black labels and white figure backgrounds."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COLORS = {
    'proposed': '#166A89', 'mlp':'#D65F5F','histgb':'#B26B2B',
    'extratrees':'#437E57', 'fcnn18':'#805BA4','fusion_transformer':'#576879',
    'nominal':'#25679C', 'anomaly':'#C33932'
}


def journal_style():
    plt.rcParams.update({
        'font.family':'DejaVu Sans', 'font.size':10, 'axes.labelsize':10,
        'axes.titlesize':10, 'xtick.labelsize':8.4, 'ytick.labelsize':8.4,
        'legend.fontsize':8.2, 'figure.facecolor':'white',
        'savefig.facecolor':'white', 'axes.facecolor':'white',
        'text.color':'black', 'axes.labelcolor':'black',
        'xtick.color':'black', 'ytick.color':'black',
        'axes.edgecolor':'black', 'pdf.fonttype':42, 'ps.fonttype':42,
    })


def four_sides(ax):
    """Bottom and left have ticks; top and right are border lines without ticks."""
    for s in ('left','right','top','bottom'):
        ax.spines[s].set_visible(True)
        ax.spines[s].set_linewidth(.8)
    ax.tick_params(axis='x', top=False, bottom=True, labeltop=False, labelbottom=True, direction='out')
    ax.tick_params(axis='y', right=False, left=True, labelright=False, labelleft=True, direction='out')
    ax.grid(alpha=.12, lw=.5)
    ax.set_axisbelow(True)


def save_pdf(fig, output):
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    # All authored figures are <= 10x8 inches, no dynamic 'tight' expansion.
    w,h=fig.get_size_inches()
    assert w<=10.0+1e-6 and h<=8.0+1e-6, f'Exceeded 10x8: {(w,h)}'
    fig.savefig(output, format='pdf', facecolor='white')
    plt.close(fig)
    print('SAVED',output)
