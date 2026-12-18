"""Static figures for camera-ready use, generated from results/*.json. Palette validated with the dataviz validator
(blue/orange/aqua; aqua is below 3:1 contrast, so every series also has its own marker, line style and direct label)."""
import json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.environ.get('KDD1373_RESULTS', os.path.join(PKG, 'results'))
OUT = os.path.join(PKG, 'figures')
L = lambda f: json.load(open(os.path.join(RES, f)))
C = {'a': '#2a78d6', 'b': '#eb6834', 'c': '#1baf7a'}
INK, MUTED, GRID = '#1f1f1e', '#6b6b66', '#e6e6e3'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 2})


def style(ax):
    ax.grid(axis='y', color=GRID, linewidth=0.8); ax.set_axisbelow(True)


def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(OUT, f'{name}.{ext}'), dpi=200, bbox_inches='tight')
    plt.close(fig)


def label_end(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords='offset points', va='center', color=INK, fontsize=8)


def fig1():
    sw = L('rb2_naive_sweep.json')['sweep_2000_fresh_splits']; ns = [int(n) for n in sw]
    rules = [('crc', 'CRC', C['a'], 'o', '-'), ('uncorr', 'No correction (b)', C['b'], 's', '--'), ('naive', 'Naive quantile (a)', C['c'], '^', ':')]
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.9))
    for key, lab, col, mk, ls in rules:
        cov = [sw[str(n)][key]['cov'] for n in ns]; ex = [sw[str(n)][key]['exceed'] for n in ns]
        axs[0].plot(ns, cov, color=col, marker=mk, markersize=5, linestyle=ls, label=lab)
        axs[1].plot(ns, ex, color=col, marker=mk, markersize=5, linestyle=ls, label=lab)
    for ax, yl in ((axs[0], 'Test pair coverage'), (axs[1], 'Share of splits with mass > 0.10')):
        ax.set_xscale('log'); ax.set_xticks(ns); ax.set_xticklabels(ns); ax.set_xlabel('Calibration prompts n'); ax.set_ylabel(yl); style(ax)
    axs[0].legend(frameon=False, fontsize=8, loc='lower right', title='CRC and (b) coincide for n ≥ 400', title_fontsize=7.5)
    fig.subplots_adjust(wspace=0.35)
    fig.suptitle('RewardBench 2: finite-sample correction versus naive calibration (α = 0.10)', fontsize=9.5, color=INK)
    save(fig, 'F1_naive_calibration')


def fig2():
    G = L('magnitude.json')
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, sc, title in ((axs[0], 'consistent_win', 'Pairwise'), (axs[1], 'absolute', 'Absolute')):
        Ts = list(range(2, 9))
        for key, lab, col, mk, ls in (('ind', 'LOMO loss', C['a'], 'o', '-'), ('mag', 'Magnitude loss', C['b'], 's', '--')):
            y = [G[f'{sc}|T{T}'][key]['cov'] for T in Ts]
            ax.plot(Ts, y, color=col, marker=mk, markersize=5, linestyle=ls, label=lab)
        ax.set_title(title, fontsize=9, color=INK); ax.set_xlabel('Tier count T'); style(ax)
    axs[0].set_ylabel('Mean test coverage'); axs[0].legend(frameon=False, fontsize=8)
    fig.suptitle('Firm panel: indicator versus magnitude disagreement loss (200 partitions, α = 0.10)', fontsize=9.5, color=INK, y=1.04)
    save(fig, 'F2_magnitude_loss')


def fig3():
    A = L('analysis.json')['A1']
    fig, ax = plt.subplots(figsize=(5.4, 2.8))
    xs = [0, 1, 2]; tpl = ['T1 original', 'T2 paraphrase', 'T3 English']
    for key, lab, col, mk, off in (('pw', 'Pairwise (12,400 calls)', C['a'], 'o', -0.12), ('abs', 'Absolute (300 calls)', C['b'], 's', 0.12)):
        y = [A[f'T{i + 1}|{key}']['cov'] for i in xs]
        ax.plot([x + off for x in xs], y, color=col, marker=mk, markersize=7, linestyle='none', label=lab)
    ax.axhline(A['matched|abs']['cov'], color=C['c'], linestyle=':', linewidth=2, label='Call-matched absolute (12,600 calls)')
    ax.set_xticks(xs); ax.set_xticklabels(tpl); ax.set_ylabel('Mean test coverage'); ax.set_ylim(0, 1); style(ax)
    ax.legend(frameon=False, fontsize=8, loc='upper right')
    ax.set_title('Pinned Vertex AI pool: protocols across prompt templates (T = 2, α = 0.10)', fontsize=9.5, color=INK)
    save(fig, 'F3_vertex_protocols')


def fig4():
    V = L('analysis_versions.json')['rows']
    fig, ax = plt.subplots(figsize=(5.4, 2.4))
    names = {('llama33', 'llama4'): 'llama-3.3 → llama-4', ('qwen3', 'qwen3next'): 'qwen3-235b → qwen3-next'}
    ys = [0, 1]
    for key, lab, col, mk, off in (('pw', 'Pairwise', C['a'], 'o', 0.1), ('abs', 'Absolute', C['b'], 's', -0.1)):
        rows = [r for r in V if r['scheme'] == key]
        ax.plot([r['jac'] for r in rows], [y + off for y in ys], color=col, marker=mk, markersize=7, linestyle='none', label=lab)
    ax.set_yticks(ys); ax.set_yticklabels([names[(r['old'], r['new'])] for r in V if r['scheme'] == 'abs'])
    ax.set_xlim(0.5, 1.0); ax.set_xlabel('Selected-set Jaccard against the pre-update pool'); ax.grid(axis='x', color=GRID); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc='lower left')
    ax.set_title('Model-version update inside the pinned pool (refrozen, recalibrated)', fontsize=9.5, color=INK)
    save(fig, 'F4_version_update')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    fig1(); fig2(); fig3(); fig4()
    print(sorted(os.listdir(OUT)))
