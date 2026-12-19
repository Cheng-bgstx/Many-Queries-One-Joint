"""Legacy tables and figures from the pre-revision manuscript. Requires the full original result tree.

Reads repro/results_v2 (16-attribute study) and repro/results (8-attribute studies); writes
paper/tables/*.tex, paper/numbers.tex (\newcommand macros used in the text) and paper/figures/*.pdf.
Bootstrap: 5000 resamples over test edges, seed 0, percentile 95% intervals; differences are paired by edge.
Usage: python make_paper_assets.py
"""
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'v2'))
from layout import ROOT as WORKSPACE
import audit_images  # noqa: E402
from core import ATTRS, labels  # noqa: E402

P = (WORKSPACE / 'legacy_paper')
(P/'tables').mkdir(exist_ok=True, parents=True)
(P/'figures').mkdir(exist_ok=True, parents=True)
V2 = (WORKSPACE / 'repro/results_v2')
V1 = (WORKSPACE / 'repro/results')
RNG = np.random.default_rng(0)
NUM = {}

LABEL = {'direct': 'Direct (implicit completion)', 'qwen2.5-3b_expand': 'Qwen2.5-3B prompt expansion',
         'llama3.1-8b_expand': 'Llama-3.1-8B prompt expansion', 'anyorder_pq': 'Any-order net, per request',
         'qwen3-8b_expand': 'Qwen3-8B prompt expansion', 'qwen3-8b_dist': 'Qwen3-8B, distilled joint',
         'qwen2.5-3b_dist': 'Qwen2.5-3B, distilled joint', 'llama3.1-8b_dist': 'Llama-3.1-8B, distilled joint',
         'anyorder_dist': 'Any-order net, distilled joint', 'pcd_data': 'Data-trained joint (PCD)',
         'oracle': 'Oracle-PCD (empirical $q^\\star$)'}
KIND = {'direct': 'q', 'qwen2.5-3b_expand': 'q', 'llama3.1-8b_expand': 'q', 'anyorder_pq': 'q', 'qwen3-8b_expand': 'q', 'qwen3-8b_dist': 'j',
        'qwen2.5-3b_dist': 'j', 'llama3.1-8b_dist': 'j', 'anyorder_dist': 'j', 'pcd_data': 'j', 'oracle': 'r'}
ALPHA = {'direct': 'Direct', 'qwen2.5-3b_expand': 'QwenExpand', 'llama3.1-8b_expand': 'LlamaExpand', 'anyorder_pq': 'AnyPq',
         'qwen2.5-3b_dist': 'QwenDist', 'llama3.1-8b_dist': 'LlamaDist', 'anyorder_dist': 'AnyDist', 'pcd_data': 'Pcd',
         'oracle': 'Oracle', 'qwen3-8b_expand': 'QwenThreeExpand', 'qwen3-8b_dist': 'QwenThreeDist'}
ORDER = ['direct', 'qwen2.5-3b_expand', 'qwen2.5-3b_dist', 'llama3.1-8b_expand', 'llama3.1-8b_dist',
         'qwen3-8b_expand', 'qwen3-8b_dist', 'anyorder_pq', 'anyorder_dist', 'pcd_data', 'oracle']


def f3(x, d=3):
    s = f'{x:.{d}f}'
    if float(s) == 0:
        s = s.lstrip('-')
    s = s.replace('0.', '.', 1) if s.startswith(('0.', '-0.')) else s
    return s.replace('-', '$-$') if s.startswith('-') else s


def pct(x, d=0):
    s = f'{100*x:.{d}f}'
    if float(s) == 0:
        s = s.lstrip('-')
    return s.replace('-', '$-$') if s.startswith('-') else s


def ci(x):
    x = np.asarray(x, float)
    b = [x[RNG.integers(0, len(x), len(x))].mean() for _ in range(5000)]
    return [float(x.mean()), *np.percentile(b, [2.5, 97.5])]


def fci(c, d=3):
    return f'{f3(c[0], d)} [{f3(c[1], d)}, {f3(c[2], d)}]'


def num(name, value):
    NUM[name] = value
    if isinstance(value, str) and ' [' in value:  # also a point-only version for running text
        NUM[name + 'M'] = value.split(' [')[0]


# ------------------------------------------------------------------ 16-attribute study: plan level
def present(a):
    return a == 'direct' or ((V2/f'plan_audit_{a}.json').exists() and
                             len(list((V2/f'img_sdxl-turbo_{a}').glob('edge*.npz'))) == 64)


def plan_level():
    internal = json.load(open(V2/'internal_audit.json'))
    rows, per = {}, {}
    for a in ORDER:
        if a == 'direct' or not present(a):
            continue
        pa = {r['edge']: r for r in json.load(open(V2/f'plan_audit_{a}.json'))['rows']}
        ia = {r['edge']: r for r in internal[a]['rows']}
        E = sorted(pa)
        per[a] = {'target': np.array([pa[e]['target_exlci3'] for e in E]),
                  'fid': np.array([pa[e]['fidelity_tv3'] for e in E]),
                  'internal': np.array([ia[e]['internal_exlci3'] for e in E]),
                  'rgap': np.array([abs(ia[e]['w_self']-ia[e]['q_r1']) for e in E])}
        rows[a] = {k: ci(v) for k, v in per[a].items()}
    lines = []
    for a in [a for a in ORDER[1:] if a in rows]:
        r = rows[a]
        bold = KIND[a] == 'j' and a != 'oracle'
        lines.append(f"{LABEL[a]} & {fci(r['internal'])} & {f3(r['rgap'][0])} & {fci(r['target'])} & {fci(r['fid'])}\\\\")
        if a in ('qwen2.5-3b_dist', 'llama3.1-8b_dist', 'qwen3-8b_dist', 'anyorder_dist'):
            lines.append('\\addlinespace[2pt]')
    (P/'tables/tab_plan.tex').write_text('\n'.join(lines)+'\n')
    for m in [m for m in ('qwen2.5-3b', 'llama3.1-8b', 'qwen3-8b') if f'{m}_dist' in rows]:
        t = {'qwen2.5-3b': 'Qwen', 'llama3.1-8b': 'Llama', 'qwen3-8b': 'QwenThree'}[m]
        for k in ('internal', 'target', 'fid'):
            num(f'{t}Expand{k.capitalize()}', fci(rows[f'{m}_expand'][k]))
            num(f'{t}Dist{k.capitalize()}', fci(rows[f'{m}_dist'][k]))
            num(f'{t}DistMinus{k.capitalize()}', fci(ci(per[f'{m}_dist'][k]-per[f'{m}_expand'][k])))
        num(f'{t}Rgap', f3(rows[f'{m}_expand']['rgap'][0]))
    red = [1-rows[f'{m}_dist']['target'][0]/rows[f'{m}_expand']['target'][0] for m in ('qwen2.5-3b', 'llama3.1-8b', 'qwen3-8b') if f'{m}_dist' in rows]
    num('targetRedMin', f'{100*min(red):.0f}'); num('targetRedMax', f'{100*max(red):.0f}')
    for a in ('oracle', 'pcd_data', 'anyorder_pq', 'anyorder_dist'):
        num(f"{ALPHA[a]}Internal", fci(rows[a]['internal']))
        num(f"{ALPHA[a]}Target", fci(rows[a]['target']))
    for m in [m for m in ('qwen2.5-3b', 'llama3.1-8b', 'qwen3-8b') if f'{m}_dist' in rows]:
        st = json.load(open(V2/f'llm_plans_{m}_test_stats.json'))
        t = {'qwen2.5-3b': 'Qwen', 'llama3.1-8b': 'Llama', 'qwen3-8b': 'QwenThree'}[m]
        num(f'{t}Reject', f"{100*st['rejected']/st['calls']:.1f}")
        num(f'{t}LockViol', f"{100*st['lock_violations']/st['requested_values']:.2f}")
    return rows, per


# ------------------------------------------------------------------ 16-attribute study: image level
def image_level():
    data = {a: audit_images.per_edge('sdxl-turbo', a) for a in ORDER if present(a)}
    data = {a: v for a, v in data.items() if v}
    common = sorted(set.intersection(*[set(v) for v in data.values()]))
    num('imgEdges', str(len(common)))
    g = lambda a, k: np.array([data[a][e][k] for e in common])
    rows = {a: {k: ci(g(a, k)) for k in data[a][common[0]]} for a in data}
    D, O = g('direct', 'exlci3'), g('oracle', 'exlci3')
    for a in data:
        if a in ('direct', 'oracle'):
            continue
        A = g(a, 'exlci3')
        close = lambda i: 1-(A[i].mean()-O[i].mean())/(D[i].mean()-O[i].mean())
        b = [close(RNG.integers(0, len(A), len(A))) for _ in range(5000)]
        rows[a]['closure'] = [close(np.arange(len(A))), *np.percentile(b, [2.5, 97.5])]
    lines = []
    for a in ORDER:
        if a not in data:
            continue
        r = rows[a]
        cl = '0' if a == 'direct' else ('100' if a == 'oracle' else
                                        f"{pct(r['closure'][0])} [{pct(r['closure'][1])}, {pct(r['closure'][2])}]")
        tr = f3(r['trace_attr'][0]) if 'trace_attr' in r else '--'
        lines.append(f"{LABEL[a]} & {fci(r['exlci3'])} & {cl} & {f3(r['fidelity_tv3'][0])} & {f3(r['lock_acc'][0])} & {tr}\\\\")
        if a in ('qwen2.5-3b_dist', 'llama3.1-8b_dist', 'qwen3-8b_dist', 'anyorder_dist'):
            lines.append('\\addlinespace[2pt]')
    (P/'tables/tab_image.tex').write_text('\n'.join(lines)+'\n')
    pairs = {'QwenDistMinusExpand': ('qwen2.5-3b_dist', 'qwen2.5-3b_expand'),
             'LlamaDistMinusExpand': ('llama3.1-8b_dist', 'llama3.1-8b_expand'),
             'AnyDistMinusPq': ('anyorder_dist', 'anyorder_pq'), 'LlamaExpandMinusDirect': ('llama3.1-8b_expand', 'direct'),
             'QwenExpandMinusDirect': ('qwen2.5-3b_expand', 'direct'), 'PcdMinusLlamaExpand': ('pcd_data', 'llama3.1-8b_expand'),
             'PcdMinusOracle': ('pcd_data', 'oracle'), 'LlamaDistMinusDirect': ('llama3.1-8b_dist', 'direct'),
             'QwenThreeDistMinusExpand': ('qwen3-8b_dist', 'qwen3-8b_expand'), 'QwenThreeExpandMinusDirect': ('qwen3-8b_expand', 'direct')}
    out = {}
    for n, (a, b) in pairs.items():
        if a in data and b in data:
            for k, kk in (('exlci3', 'Ex'), ('fidelity_tv3', 'Fid'), ('lock_acc', 'Lock')):
                c = ci(g(a, k)-g(b, k)); out[f'{n}{kk}'] = c
                num(f'img{n}{kk}', fci(c))
    for a in data:
        t = ALPHA[a]
        num(f'img{t}Ex', fci(rows[a]['exlci3']))
        num(f'img{t}Fid', f3(rows[a]['fidelity_tv3'][0]))
        num(f'img{t}Lock', f3(rows[a]['lock_acc'][0]))
        if 'closure' in rows[a]:
            num(f'img{t}Closure', pct(rows[a]['closure'][0]))
        if 'trace_attr' in rows[a]:
            num(f'img{t}Trace', f3(rows[a]['trace_attr'][0]))
    return rows, data, common


# ------------------------------------------------------------------ ablation
def ablation():
    d = json.load(open(V2/'distill_ablation.json'))
    lines = []
    for src, name in (('qwen2.5-3b', 'Qwen2.5-3B'), ('llama3.1-8b', 'Llama-3.1-8B')):
        for C in (64, 256):
            cells = [f"{f3(d[f'{src}|C{C}|m{m}']['fidelity_tv3'])} / {f3(d[f'{src}|C{C}|m{m}']['target_exlci3'])}"
                     for m in (10, 25, 50, 150)]
            lines.append(f"{name} & {C} & " + ' & '.join(cells) + '\\\\')
    (P/'tables/tab_ablation.tex').write_text('\n'.join(lines)+'\n')


# ------------------------------------------------------------------ 8-attribute studies (earlier protocol)
def eight_attribute():
    sh, ce = json.load(open(V1/'shapes_test_table.json'))['pooled'], json.load(open(V1/'celeba_test_table.json'))['pooled']
    sx, fx = json.load(open(V1/'t2i_sdxl_test_table.json'))['rows'], json.load(open(V1/'t2i_flux_test_table.json'))['rows']
    q = json.load(open(V1/'celeba_quality_test.json'))['metrics']
    cl = lambda r, k='gap_closure': f"{pct(r[k])} [{pct(r[k+'_ci95'][0])}, {pct(r[k+'_ci95'][1])}]"
    cl2 = lambda r: f"{pct(r['gap_closure_exlci'], 1)} [{pct(r['gap_closure_exlci_ci95'][0], 1)}, {pct(r['gap_closure_exlci_ci95'][1], 1)}]"
    lines = [
        f"Shapes3D (128) & {f3(sh['rows']['direct']['exlci'], 4)} & {f3(sh['rows']['ar_jpcd_opt']['exlci'], 4)} & {f3(sh['rows']['oracle_pcd']['exlci'], 4)} & {cl(sh['rows']['ar_jpcd_opt'])}\\\\",
        f"CelebA (192) & {f3(ce['rows']['direct']['exlci'], 4)} & {f3(ce['rows']['ar_jpcd']['exlci'], 4)} & {f3(ce['rows']['oracle_pcd']['exlci'], 4)} & {cl(ce['rows']['ar_jpcd'], 'gap_closure_exlci')}\\\\",
        f"SDXL-Turbo (64) & {f3(sx['direct']['exlci'])} & {f3(sx['ar_jpcd']['exlci'], 4)} & {f3(sx['oracle_pcd']['exlci'], 4)} & {cl2(sx['ar_jpcd'])}\\\\",
        f"FLUX.1-schnell (64) & {f3(fx['direct']['exlci'])} & {f3(fx['ar_jpcd']['exlci'], 4)} & {f3(fx['oracle_pcd']['exlci'], 4)} & {cl2(fx['ar_jpcd'])}\\\\",
    ]
    (P/'tables/tab_eight.tex').write_text('\n'.join(lines)+'\n')
    num('fidDirect', f"{q['direct']['fid_global']:.2f}"); num('fidAr', f"{q['ar_jpcd']['fid_global']:.2f}")
    for name, r in (('Sdxl', sx), ('Flux', fx)):
        for a, t in (('llm_expand', 'Qwen'), ('llm_expand_llama', 'Llama'), ('llm_distilled', 'QwenDist')):
            num(f'eight{name}{t}Closure', pct(r[a]['gap_closure_exlci']))
    # exact canonical-record audit of six planners
    fam = json.load(open(V1/'llm_family_table.json'))
    lines = []
    for m, n in (('qwen2.5-0.5b', 'Qwen2.5-0.5B'), ('qwen2.5-3b', 'Qwen2.5-3B'), ('qwen2.5-7b', 'Qwen2.5-7B'),
                 ('qwen2.5-14b', 'Qwen2.5-14B'), ('qwen3-8b', 'Qwen3-8B'), ('llama3.1-8b', 'Llama-3.1-8B')):
        r = fam[m]
        lines.append(f"{n} & {fci(r['internal_lci'])} & {f3(r['target_lci'][0])} & {f3(r['lock_violation'][0])} & "
                     f"{r['eff_support'][0]:.1f} & {f3(r['completion_tv'][0])} & {f3(r['distilled_completion_tv'][0])}\\\\")
    (P/'tables/tab_canonical.tex').write_text('\n'.join(lines)+'\n')
    c = json.load(open(V1/'celeba_controls.json'))['rows']
    for a, t in (('pfd', 'Pfd'), ('pft', 'Pft')):
        num(f'ctrl{t}Closure', f"{pct(c[a]['gap_closure'][0])} [{pct(c[a]['gap_closure'][1])}, {pct(c[a]['gap_closure'][2])}]")
        num(f'ctrl{t}Ex', f3(c[a]['exlci'][0])); num(f'ctrl{t}Rtv', f3(c[a]['realized_tv'][0]))
    num('ctrlDirectEx', f3(c['direct']['exlci'][0])); num('ctrlArEx', f3(c['ar_jpcd']['exlci'][0]))
    num('ctrlDirectRtv', f3(c['direct']['realized_tv'][0]))
    cf = json.load(open(V1/'canonical_vs_free_sampling.json'))
    num('canonFreeQwen', fci([cf['qwen2.5-3b']['excess'][0], *cf['qwen2.5-3b']['excess'][1:]]))
    num('canonFreeLlama', fci([cf['llama3.1-8b']['excess'][0], *cf['llama3.1-8b']['excess'][1:]]))


# ------------------------------------------------------------------ figures
def figures(img_rows, plan_rows, data, common):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import os
    os.environ['PATH'] = '/opt/.TinyTeX/bin/x86_64-linux:' + os.environ['PATH']
    # text through LaTeX (Times via newtx): every figure font is an embedded Type 1 font, as AAAI requires
    plt.rcParams.update({'font.family': 'serif', 'font.size': 7.5, 'axes.linewidth': .6, 'xtick.major.width': .6,
                         'ytick.major.width': .6, 'text.usetex': True,
                         'text.latex.preamble': r'\usepackage{newtxtext,newtxmath}'})
    col = {'q': '#eb6834', 'j': '#2a78d6', 'r': '#52514e'}; mk = {'q': 's', 'j': 'o', 'r': 'D'}
    arms = [a for a in ORDER if a in img_rows]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.0), sharey=True, gridspec_kw={'wspace': .06})
    for ax, (title, getter) in zip(axes, (
            ('Plan level: internal ExLCI$_3$ (own refinement law)', lambda a: plan_rows.get(a, {}).get('internal')),
            ('Images (SDXL-Turbo): target ExLCI$_3$', lambda a: img_rows[a]['exlci3']))):
        for i, a in enumerate(arms):
            c = getter(a)
            if c is None:
                ax.text(0.002, i, 'n/a (no plan)', va='center', fontsize=6.5, color='#52514e')
                continue
            ax.errorbar(c[0], i, xerr=[[c[0]-c[1]], [c[2]-c[0]]], fmt=mk[KIND[a]], color=col[KIND[a]], ms=4.2,
                        elinewidth=1.1, capsize=0, mec='white', mew=.6)
        ax.axvline(0, color='#a3a29d', lw=.6, zorder=0)
        ax.set_title(title, fontsize=7.5); ax.grid(axis='x', color='#e6e5e0', lw=.5); ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_yticks(range(len(arms)), [LABEL[a] for a in arms])
    axes[0].invert_yaxis()
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker=mk[k], color=col[k], ls='', ms=4.2, label=l) for k, l in
         (('q', 'per-request completion'), ('j', 'one shared joint'), ('r', 'reference'))]
    axes[1].legend(handles=h, loc='lower right', frameon=False, fontsize=6.5)
    fig.savefig(P/'figures/fig_exlci.pdf', bbox_inches='tight'); plt.close(fig)

    # qualitative: coarse-request images of one test pair, six planners side by side (2x2 images each)
    E = {e['id']: e for e in json.load(open(V2/'edges_test.json'))}
    pick = [a for a in ['direct', 'qwen2.5-3b_expand', 'qwen2.5-3b_dist', 'llama3.1-8b_expand', 'llama3.1-8b_dist', 'pcd_data']
            if a in data]
    eid = max(common, key=lambda e: data['direct'][e]['exlci3'])  # (a) the pair where implicit completion is least compatible
    rest = sorted([e for e in common if e != eid], key=lambda e: data['llama3.1-8b_expand'][e]['exlci3']-data['llama3.1-8b_dist'][e]['exlci3'])
    eid2 = rest[len(rest)//2]  # (b) median-improvement pair for Llama-3.1-8B distillation (non-cherry-picked)
    short = {'direct': 'Direct\n(implicit)', 'qwen2.5-3b_expand': 'Qwen2.5-3B\nexpansion', 'qwen2.5-3b_dist': 'Qwen2.5-3B\ndistilled joint',
             'llama3.1-8b_expand': 'Llama-3.1-8B\nexpansion', 'llama3.1-8b_dist': 'Llama-3.1-8B\ndistilled joint',
             'pcd_data': 'Data-trained\njoint (PCD)'}
    fig = plt.figure(figsize=(7.0, 2.30))
    outer = fig.add_gridspec(2, 1, hspace=.22, top=.86, bottom=0, left=.035, right=1)
    for row, (ed, tag) in enumerate(((eid, '(a)'), (eid2, '(b)'))):
        gs = outer[row].subgridspec(2, 3*len(pick)-1, width_ratios=([1, 1, .18]*len(pick))[:-1], wspace=.03, hspace=.02)
        for b, a in enumerate(pick):
            th = np.load(V2/f'img_sdxl-turbo_{a}/edge{ed:03d}.npz')['thumb_coarse']
            ex_s = f3(data[a][ed]['exlci3'], 2)
            for k in range(4):
                ax = fig.add_subplot(gs[k // 2, 3*b + k % 2]); ax.imshow(th[k]); ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if k == 0:
                    if row == 0:
                        ax.set_title(f"{short[a]} ({ex_s})", fontsize=6.1, loc='left', x=0, pad=2, color='#0b0b0b', linespacing=1.0)
                    else:
                        ax.set_title(f"$\\mathrm{{ExLCI}}_3$: {ex_s}", fontsize=5.8, loc='left', x=0, pad=1.5, color='#444444')
                if b == 0 and k == 0:
                    ax.text(-0.16, 0.0, tag, transform=ax.transAxes, fontsize=7.5, va='center', ha='right')
    fig.savefig(P/'figures/fig_samples.pdf', bbox_inches='tight', dpi=300); plt.close(fig)

    # per-pair image ExLCI3: prompt expansion (x) vs its distilled joint (y), one panel per LLM
    pairs = [(m, n) for m, n in (('qwen2.5-3b', 'Qwen2.5-3B'), ('llama3.1-8b', 'Llama-3.1-8B'), ('qwen3-8b', 'Qwen3-8B'))
             if f'{m}_dist' in data]
    fig, axes = plt.subplots(1, len(pairs), figsize=(3.35, 1.2), sharex=True, sharey=True, gridspec_kw={'wspace': .12})
    lim = max(max(data[f'{m}_{k}'][e]['exlci3'] for e in common) for m, _ in pairs for k in ('expand', 'dist')) * 1.05
    for ax, (m, n) in zip(np.atleast_1d(axes), pairs):
        x = np.array([data[f'{m}_expand'][e]['exlci3'] for e in common]); y = np.array([data[f'{m}_dist'][e]['exlci3'] for e in common])
        ax.plot([-.05, lim], [-.05, lim], color='#a3a29d', lw=.6, zorder=0)
        ax.scatter(x, y, s=7, color=col['j'], edgecolors='white', linewidths=.3)
        ax.set_title(f'{n}\n{np.mean(y < x)*100:.0f}\\% of pairs below', fontsize=6.2, linespacing=1.0)
        ax.set_xlim(-.05, lim); ax.set_ylim(-.05, lim); ax.set_aspect('equal')
        ax.spines[['top', 'right']].set_visible(False); ax.tick_params(labelsize=5.5)
        ax.set_xlabel('expansion', fontsize=6.5)
        num(f"below{ {'qwen2.5-3b': 'Qwen', 'llama3.1-8b': 'Llama', 'qwen3-8b': 'QwenThree'}[m] }", f'{np.mean(y < x)*100:.0f}')
    np.atleast_1d(axes)[0].set_ylabel('distilled joint', fontsize=6.5)
    fig.savefig(P/'figures/fig_pairs.pdf', bbox_inches='tight'); plt.close(fig)
    from core import prompt
    st, mk = np.zeros(len(ATTRS), int), np.zeros(len(ATTRS), bool)
    for k, v in E[eid]['coarse'].items():
        st[int(k)], mk[int(k)] = v, True
    req = prompt(st, mk).replace('a head-and-shoulders portrait photo of a ', '').replace(', centered, looking at the camera, plain background', '')
    num('sampleRefine', ATTRS[E[eid]['refinement_factor']].replace('_', ' '))
    num('sampleEdge', str(eid)); num('sampleRequest', req)
    st, mk = np.zeros(len(ATTRS), int), np.zeros(len(ATTRS), bool)
    for k, v in E[eid2]['coarse'].items():
        st[int(k)], mk[int(k)] = v, True
    num('sampleRequestB', prompt(st, mk).replace('a head-and-shoulders portrait photo of a ', '').replace(', centered, looking at the camera, plain background', ''))
    num('sampleDirectEx', f3(data['direct'][eid]['exlci3']))


# ------------------------------------------------------------------ technical appendix
def appendix():
    from core import POOL
    R2 = (WORKSPACE / 'repro/runs_v2')
    m = json.load(open(R2/'clip_probe40/metrics.json'))['per_attr']
    pc = json.load(open(R2/'phrase_check/result.json'))
    lines = []
    for n in ATTRS:
        ph = {'Male': 'man / woman', 'Young': 'young / middle-aged', 'No_Beard': 'clean-shaven / with a beard'}.get(n, POOL[n][1])
        key = [k for k in pc if k.startswith(n+'|') and k.split('|', 1)[1] == (POOL[n][1] or '')]
        base = [k for k in pc if k == n+'|']
        rate = lambda k: f3(float(np.mean(pc[k[0]]))) if k and POOL[n][1] else '--'
        lines.append(f"{n.replace('_', ' ')} & {f3(m[n]['prevalence'])} & {f3(m[n]['balanced'])} & {ph} & {rate(base)} & {rate(key)}\\\\")
    (P/'tables/tab_attrs.tex').write_text('\n'.join(lines)+'\n')
    num('probeMacro', f3(float(np.mean([m[n]['balanced'] for n in ATTRS]))))
    mo = [k for k in pc if k.startswith('Mouth_Slightly_Open|')]
    num('mouthOld', f3(float(np.mean(pc['Mouth_Slightly_Open|with mouth slightly open']))))
    num('mouthNew', f3(float(np.mean(pc['Mouth_Slightly_Open|with mouth open, teeth visible']))))
    md = json.load(open(R2/'mixture_data.json'))
    num('mixC', str(md['selected_C']))
    num('mixValLL', ', '.join(f"$C{{=}}{c}$: $-${-v['val_ll']:.4f}" for c, v in md['by_C'].items()))
    # estimator ground truth (8-attribute, full-state)
    es = json.load(open(V1/'estimator_simulation.json'))
    lines = []
    for n in (100, 500, 1000, 4000):
        a, b, c = es['qwen2.5-3b'][f'n{n}'], es['llama3.1-8b'][f'n{n}'], es['ar_jpcd'][f'n{n}']
        lines.append(f"{n} & {f3(a['plugin_mean'])} & {f3(a['exlci_mean'])} & {a['edge_spearman']:.2f} & {f3(b['exlci_mean'])} & "
                     f"{f3(c['plugin_mean'])} & {f3(c['exlci_mean'])}\\\\")
    (P/'tables/tab_estimator.tex').write_text('\n'.join(lines)+'\n')
    num('estTrueQwen', f3(es['qwen2.5-3b']['true_target_lci'])); num('estTrueLlama', f3(es['llama3.1-8b']['true_target_lci']))
    num('estTrueAr', f3(es['ar_jpcd']['true_target_lci'], 4))
    # 8-attribute T2I rows
    lines = []
    for arm, name in (('direct', 'Direct'), ('llm_expand', 'Qwen2.5-3B expansion'), ('llm_expand_llama', 'Llama-3.1-8B expansion'),
                      ('llm_distilled', 'Qwen2.5-3B, distilled table'), ('ar_jpcd', 'PCD (AR joint, cache)'), ('oracle_pcd', 'Oracle-PCD')):
        cells = []
        for t in ('sdxl', 'flux'):
            r = json.load(open(V1/f't2i_{t}_test_table.json'))['rows'][arm]
            cl = '0' if arm == 'direct' else ('100' if arm == 'oracle_pcd' else pct(r['gap_closure_exlci']))
            cells += [f3(r['exlci']), cl, f3(r['realized_tv']), f3(r['lock_acc'])]
        lines.append(name + ' & ' + ' & '.join(cells) + '\\\\')
    (P/'tables/tab_eight_t2i.tex').write_text('\n'.join(lines)+'\n')
    # control: distillation from samples of the compatible empirical conditionals
    internal = json.load(open(V2/'internal_audit.json'))['oracle_dist']['rows']
    pa = json.load(open(V2/'plan_audit_oracle_dist.json'))['rows']
    num('OracleDistInternal', fci(ci([r['internal_exlci3'] for r in internal])))
    num('OracleDistTarget', fci(ci([r['target_exlci3'] for r in pa])))
    num('OracleDistFid', fci(ci([r['fidelity_tv3'] for r in pa])))
    for src in ('oracle', 'anyorder', 'qwen2.5-3b', 'llama3.1-8b', 'qwen3-8b'):
        j = json.load(open(R2/f'mixture_{src}_distilled.json'))
        num({'oracle': 'Oracle', 'anyorder': 'Any', 'qwen2.5-3b': 'Qwen', 'llama3.1-8b': 'Llama', 'qwen3-8b': 'QwenThree'}[src] + 'DistSamples', f"{j['samples']:,}".replace(',', '{,}'))
        num('valRequests', str(j['requests']))


# ------------------------------------------------------------------ main results table (plan + image, grouped)
def pm(c, d=3):
    """mean +- half-width of the 95% interval, one font size (AAAI tables must stay at 9-10 pt)."""
    return f'{f3(c[0], d)}$\\pm${f3((c[2]-c[1])/2, d).lstrip("0") or "0"}'


IMGCLOSE, IMGSIG, LOCKCI = {}, {}, {}


def main_table(plan_per, img_data, common):
    gi = lambda a, k: np.array([img_data[a][e][k] for e in common])
    def sig_better(a, b, get, k):  # paired 95% CI of (a - b) entirely below 0
        c = ci(get(a, k) - get(b, k)); return c[2] < 0
    def sig_higher(a, b, get, k):
        c = ci(get(a, k) - get(b, k)); return c[1] > 0
    gp = lambda a, k: plan_per[a][k]
    img = {a: {k: ci(gi(a, k)) for k in ('exlci3', 'fidelity_tv3', 'lock_acc')} for a in img_data}
    D, O = gi('direct', 'exlci3'), gi('oracle', 'exlci3')
    def closure(a):
        A = gi(a, 'exlci3'); return 100*(1-(A.mean()-O.mean())/(D.mean()-O.mean()))
    for a in img_data:
        if a not in ('direct', 'oracle'):
            IMGCLOSE[a] = closure(a)/100
    for m in ('qwen2.5-3b', 'llama3.1-8b', 'qwen3-8b'):
        if f'{m}_dist' in img_data:
            IMGSIG[m] = sig_better(f'{m}_dist', f'{m}_expand', gi, 'exlci3')
            LOCKCI[m] = ci(gi(f'{m}_dist', 'lock_acc')-gi(f'{m}_expand', 'lock_acc'))
    def cells(a, base=None):
        bold = lambda flag, x: f'\\textbf{{{x}}}' if flag else x
        if a == 'direct':
            out = ['--', '--', '--']
        else:
            p = {k: ci(gp(a, k)) for k in ('internal', 'target', 'fid')}
            out = [bold(base and sig_better(a, base, gp, 'internal'), pm(p['internal'])),
                   bold(base and sig_better(a, base, gp, 'target'), pm(p['target'])),
                   bold(base and sig_better(a, base, gp, 'fid'), f3(p['fid'][0]))]
        r = img[a]
        cl = '0' if a == 'direct' else ('100' if a == 'oracle' else pct(closure(a)/100))
        lockb = base and sig_higher(a, base, gi, 'lock_acc')
        out += [bold(base and sig_better(a, base, gi, 'exlci3'), pm(r['exlci3'])),
                bold(base and sig_better(a, base, gi, 'exlci3'), cl),
                bold(base and sig_better(a, base, gi, 'fidelity_tv3'), f3(r['fidelity_tv3'][0])),
                bold(lockb, f3(r['lock_acc'][0]))]
        return ' & '.join(out[:3]) + ' && ' + ' & '.join(out[3:])
    L = []
    L.append('\\multicolumn{9}{@{}l}{\\emph{Per-request planners without population data, and their distilled joints}}\\\\')
    L.append(f"Direct (implicit) & {cells('direct')}\\\\")
    for m, n in (('qwen2.5-3b', 'Qwen2.5-3B'), ('llama3.1-8b', 'Llama-3.1-8B'), ('qwen3-8b', 'Qwen3-8B')):
        if f'{m}_dist' not in img_data:
            continue
        L.append('\\addlinespace[3pt]')
        L.append(f"{n} expansion & {cells(f'{m}_expand')}\\\\")
        L.append(f"\\rowcolor{{oursbg}}\\quad$\\hookrightarrow$ distilled joint (ours) & {cells(f'{m}_dist', f'{m}_expand')}\\\\")
    L.append('\\midrule')
    L.append('\\multicolumn{9}{@{}l}{\\emph{Completers trained on population data}}\\\\')
    L.append(f"Any-order net, per request & {cells('anyorder_pq')}\\\\")
    L.append(f"\\quad$\\hookrightarrow$ distilled joint & {cells('anyorder_dist')}\\\\")
    L.append(f"Data-trained joint (PCD) & {cells('pcd_data')}\\\\")
    L.append('\\midrule')
    L.append(f"\\textcolor{{refgray}}{{Oracle-PCD (empirical $q^\\star$)}} & {cells('oracle')}\\\\")
    (P/'tables/tab_main.tex').write_text('\n'.join(L)+'\n')


def ablation_main():
    d = json.load(open(V2/'distill_ablation.json'))
    L = []
    for m in (10, 25, 50, 150):
        row = [str(m)]
        for src in ('qwen2.5-3b', 'llama3.1-8b'):
            r = d[f'{src}|C256|m{m}']
            row += [f3(r['fidelity_tv3']), f3(r['target_exlci3'])]
        L.append(row[0] + ' & ' + ' & '.join(row[1:3]) + ' && ' + ' & '.join(row[3:5]) + '\\\\')
    (P/'tables/tab_ablation_main.tex').write_text('\n'.join(L)+'\n')


def projection_order():
    d = json.load(open(V2/'projection_order.json'))
    names = {'direct': 'Direct', 'qwen2.5-3b_expand': 'Qwen2.5-3B exp.', 'qwen2.5-3b_dist': '\\quad distilled (ours)',
             'llama3.1-8b_expand': 'Llama-3.1-8B exp.', 'llama3.1-8b_dist': '\\quad distilled (ours)',
             'qwen3-8b_expand': 'Qwen3-8B exp.', 'qwen3-8b_dist': '\\quad distilled (ours)', 'pcd_data': 'Data-trained joint',
             'oracle': 'Oracle-PCD'}
    L = []
    for a, n in names.items():
        r = d[a]
        pre = '\\rowcolor{oursbg}' if a.endswith('_dist') else ''
        L.append(pre + n + ' & ' + ' & '.join(f3(r[str(o)]) for o in (1, 2, 3, 4)) + '\\\\')
        if a in ('direct', 'qwen2.5-3b_dist', 'llama3.1-8b_dist', 'qwen3-8b_dist'):
            L.append('\\addlinespace[2pt]')
    (P/'tables/tab_order.tex').write_text('\n'.join(L)+'\n')
    cl = lambda a, o: 1-(d[a][str(o)]-d['oracle'][str(o)])/(d['direct'][str(o)]-d['oracle'][str(o)])
    num('orderLlamaDistCloseOne', pct(cl('llama3.1-8b_dist', 1))); num('orderLlamaDistCloseFour', pct(cl('llama3.1-8b_dist', 4)))


def attribute_errors():
    """Plan level: mean |P^S(k) - q*(k | a_S)| over test pairs for each open attribute k, expansion vs distilled joint."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tr = labels('train'); E = json.load(open(V2/'edges_test.json'))
    llms = [(m, n) for m, n in (('qwen2.5-3b', 'Qwen2.5-3B'), ('llama3.1-8b', 'Llama-3.1-8B'), ('qwen3-8b', 'Qwen3-8B'))
            if (V2/f'plans_{m}_dist.npz').exists()]
    err = {}
    for m, _ in llms:
        for kind in ('expand', 'dist'):
            z = np.load(V2/f'plans_{m}_{kind}.npz'); acc = [[] for _ in ATTRS]
            for e in E:
                S = [int(k) for k in e['coarse']]
                ref = tr[np.all(tr[:, S] == list(e['coarse'].values()), 1)].mean(0)
                got = z[f"e{e['id']}_coarse"].mean(0)
                for k in range(len(ATTRS)):
                    if k not in S:
                        acc[k].append(abs(got[k]-ref[k]))
            err[(m, kind)] = np.array([np.mean(a) for a in acc])
    order = np.argsort(-np.mean([err[(m, 'expand')] for m, _ in llms], 0))
    plt.rcParams.update({'font.family': 'serif', 'font.size': 7.5, 'axes.linewidth': .6})
    fig, axes = plt.subplots(1, len(llms), figsize=(7.0, 2.25), sharey=True, sharex=True, gridspec_kw={'wspace': .08})
    y = np.arange(len(ATTRS))
    for ax, (m, n) in zip(axes, llms):
        a, b = err[(m, 'expand')][order], err[(m, 'dist')][order]
        for i in range(len(y)):
            ax.plot([b[i], a[i]], [y[i], y[i]], color='#d9d8d4', lw=1.1, zorder=0)
        ax.scatter(a, y, s=14, marker='s', color='#eb6834', label='prompt expansion', zorder=2, edgecolors='white', linewidths=.4)
        ax.scatter(b, y, s=14, marker='o', color='#2a78d6', label='distilled joint', zorder=3, edgecolors='white', linewidths=.4)
        ax.set_title(n, fontsize=7.5); ax.grid(axis='x', color='#eeede9', lw=.5); ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False); ax.set_xlabel('mean $|P^S(a_k)-q^\\star(a_k\\mid a_S)|$', fontsize=7)
    axes[0].set_yticks(y, [ATTRS[i].replace('_', ' ').replace('Wearing ', '').replace('No Beard', 'No beard') for i in order])
    axes[0].invert_yaxis()
    axes[-1].legend(loc='lower right', frameon=False, fontsize=6.5)
    fig.savefig(P/'figures/fig_attr.pdf', bbox_inches='tight'); plt.close(fig)
    worst = [ATTRS[i].replace('_', ' ').lower() for i in order[:3]]
    num('attrWorst', ', '.join(worst))
    imp = np.mean([np.mean(err[(m, 'dist')] < err[(m, 'expand')]) for m, _ in llms])
    num('attrImproved', f'{100*imp:.0f}')


def ablation_table2():
    """Main-text ablation table: target ExLCI3 of the distilled joint on test requests (plans, 2000 per stream)."""
    a = json.load(open(V2/'distill_ablation.json')); x = json.load(open(V2/'distill_extra.json'))
    L = ['\\multicolumn{4}{@{}l}{\\emph{Samples per request $m$} (all requests)}\\\\']
    for m in (10, 25, 50, 150):
        cells = [f3(a[f'qwen2.5-3b|C256|m{m}']['target_exlci3']), f3(a[f'llama3.1-8b|C256|m{m}']['target_exlci3']),
                 f3(x[f'budget|qwen3-8b|C256|m{m}']['target_exlci3']) if m <= 50 else '--']
        L.append(f'\\quad $m={m}$ & ' + ' & '.join(cells) + '\\\\')
    L.append('\\midrule')
    L.append('\\multicolumn{4}{@{}l}{\\emph{Validation requests $|\\mathcal S|$} ($m=25$)}\\\\')
    for n in (64, 256, 748):
        L.append(f'\\quad $|\\mathcal S|={n}$ & ' + ' & '.join(f3(x[f'requests|{s}|{n}']['target_exlci3']) for s in
                                                                ('qwen2.5-3b', 'llama3.1-8b', 'qwen3-8b')) + '\\\\')
    L.append('\\midrule')
    sd = {s: np.std([x[f'seeds|{s}|{i}']['target_exlci3'] for i in range(5)], ddof=1) for s in ('qwen2.5-3b', 'llama3.1-8b', 'qwen3-8b')}
    mu = {s: np.mean([x[f'seeds|{s}|{i}']['target_exlci3'] for i in range(5)]) for s in sd}
    L.append('s.d.\\ over 5 initializations & ' + ' & '.join(f3(sd[s]) for s in sd) + '\\\\')
    # B5/B6: fidelity (triple TV to the population) against capacity and against added real records
    dc = json.load(open(V2/'distill_data_capacity.json')); LL = ('qwen2.5-3b', 'llama3.1-8b', 'qwen3-8b')
    L.append('\\midrule')
    L.append('\\multicolumn{4}{@{}l}{\\emph{Components $C$}, fidelity (real data alone)}\\\\')
    for C in (16, 256, 1024):
        L.append(f"\\quad $C={C}$ ({f3(dc[f'capacity|real|{C}']['fidelity_tv3'])}) & " +
                 ' & '.join(f3(dc[f'capacity|{s}|{C}']['fidelity_tv3']) for s in LL) + '\\\\')
    L.append('\\midrule')
    L.append('\\multicolumn{4}{@{}l}{\\emph{Real records $k$} at weight $\\frac12$, fidelity (alone)}\\\\')
    for k, lab in ((100, '100'), (1000, '1k'), (10000, '10k')):
        L.append(f"\\quad $k=\\text{{{lab}}}$ ({f3(dc[f'real_only|{k}']['fidelity_tv3'])}) & " +
                 ' & '.join(f3(dc[f'balanced|{s}|{k}']['fidelity_tv3']) for s in LL) + '\\\\')
    for s, t in zip(LL, ('Qwen', 'Llama', 'QwenThree')):
        num(f'mixFidZero{t}', f3(dc[f'mixing|{s}|0']['fidelity_tv3']))
        num(f'mixFidTenK{t}', f3(dc[f'balanced|{s}|10000']['fidelity_tv3']))
        num(f'mixFidTenKCount{t}', f3(dc[f'mixing|{s}|10000']['fidelity_tv3']))
        num(f'mixTargetTenK{t}', f3(dc[f'balanced|{s}|10000']['target_exlci3']))
        num(f'capFidRange{t}', f"{f3(min(dc[f'capacity|{s}|{C}']['fidelity_tv3'] for C in (16, 64, 256, 1024)))}--"
                                f"{f3(max(dc[f'capacity|{s}|{C}']['fidelity_tv3'] for C in (16, 64, 256, 1024)))}")
    num('mixAlphaMax', f"{max(dc[f'mixing|{s}|10000']['alpha'] for s in LL):.2f}".lstrip('0'))
    num('realOnlyFidHundred', f3(dc['real_only|100']['fidelity_tv3'])); num('realOnlyFidTenK', f3(dc['real_only|10000']['fidelity_tv3']))
    num('capRealFidSixteen', f3(dc['capacity|real|16']['fidelity_tv3'])); num('capRealFidMax', f3(dc['capacity|real|1024']['fidelity_tv3']))
    (P/'tables/tab_ablation2.tex').write_text('\n'.join(L)+'\n')
    for s, t in (('qwen2.5-3b', 'Qwen'), ('llama3.1-8b', 'Llama'), ('qwen3-8b', 'QwenThree')):
        num(f'seedSd{t}', f3(sd[s])); num(f'seedSdFid{t}', f3(np.std([x[f'seeds|{s}|{i}']['fidelity_tv3'] for i in range(5)], ddof=1)))
        c = x[f'c2f|{s}']
        num(f'cf{t}Short', f3(c['short_only']['target_exlci3'])); num(f'cf{t}All', f3(c['all_requests']['target_exlci3']))
        num(f'cf{t}Exp', f3(c['expansion']['target_exlci3']))
        num(f'cf{t}ShortFid', f3(c['short_only']['fidelity_tv3'])); num(f'cf{t}ExpFid', f3(c['expansion']['fidelity_tv3']))
    num('cfPairs', str(x['c2f|n_test_pairs'])); num('cfShortReq', str(x['c2f|qwen2.5-3b']['n_short_requests']))
    num('seedSdMax', f3(max(sd.values())))


def domains_and_instructions():
    """Plan-level generality: domains (faces / birds / scenes) and planner instruction & size (CelebA)."""
    base = (WORKSPACE / 'repro')
    L = []
    dn = {'celeba': 'Faces (16)', 'cub': 'Birds (14)', 'sun': 'Scenes (12)', 'awa2': 'Animals (14)'}
    for d, rs in (('celeba', V2), ('cub', base/'results_v2_cub'), ('sun', base/'results_v2_sun'), ('awa2', base/'results_v2_awa2')):
        if d != 'celeba' and not (rs/'image_summary.json').exists():
            continue
        ia = json.load(open(rs/'internal_audit.json'))
        first = True
        for m, n in (('qwen2.5-3b', 'Qwen2.5-3B'), ('llama3.1-8b', 'Llama-3.1-8B'), ('qwen3-8b', 'Qwen3-8B')):
            if f'{m}_dist' not in ia or (d != 'celeba' and m not in json.load(open(rs/'image_summary.json'))['paired']):
                continue
            g = lambda a, k: np.array([r[k] for r in json.load(open(rs/f'plan_audit_{a}.json'))['rows']])
            ie = np.array([r['internal_exlci3'] for r in ia[f'{m}_expand']['rows']])
            idd = np.array([r['internal_exlci3'] for r in ia[f'{m}_dist']['rows']])
            te, td = g(f'{m}_expand', 'target_exlci3'), g(f'{m}_dist', 'target_exlci3')
            fe, fd = g(f'{m}_expand', 'fidelity_tv3'), g(f'{m}_dist', 'fidelity_tv3')
            dt, df = ci(td-te), ci(fd-fe)
            bold = lambda c, x: f'\\textbf{{{x}}}' if c[2] < 0 else x
            if d == 'celeba':
                im = json.load(open(V2/'image_table_sdxl-turbo.json')) if False else None
                ce, cd = IMGCLOSE[f'{m}_expand'], IMGCLOSE[f'{m}_dist']; sig = IMGSIG[m]
            else:
                isum = json.load(open(rs/'image_summary.json'))
                ce, cd = isum['arms'][f'{m}_expand']['closure'][0], isum['arms'][f'{m}_dist']['closure'][0]
                sig = isum['paired'][m]['exlci3'][2] < 0
            img = f"{pct(ce)} $\\to$ " + (f"\\textbf{{{pct(cd)}}}" if sig else pct(cd))
            st_p = rs/f'llm_plans_{m}_test_stats.json'
            rej = f"{100*json.load(open(st_p))['rejected']/json.load(open(st_p))['calls']:.0f}" if st_p.exists() else '--'
            L.append(f"{dn[d] if first else ''} & {n} & {rej} & {f3(ie.mean())} $\\to$ {f3(idd.mean())} & "
                     f"{f3(te.mean())} $\\to$ {bold(dt, f3(td.mean()))} & {f3(fe.mean())} $\\to$ {bold(df, f3(fd.mean()))} & {img}\\\\")
            first = False
            num(f"dom{ {'celeba': 'Celeba', 'cub': 'Cub', 'sun': 'Sun', 'awa2': 'Awa'}[d] }{ {'qwen2.5-3b': 'Qwen', 'llama3.1-8b': 'Llama', 'qwen3-8b': 'QwenThree'}[m] }Internal", f3(ie.mean()))
        L.append('\\addlinespace[2pt]')
    (P/'tables/tab_domains.tex').write_text('\n'.join(L[:-1])+'\n')
    # request accuracy: significant drops (distilled - expansion) over all planner-domain pairs
    nsig, npair, worst = 0, 0, 0.
    for m in ('qwen2.5-3b', 'llama3.1-8b', 'qwen3-8b'):
        if m in LOCKCI:
            npair += 1; nsig += LOCKCI[m][2] < 0; worst = min(worst, LOCKCI[m][0])
    for d in ('cub', 'sun', 'awa2'):
        isum = json.load(open(base/f'results_v2_{d}'/'image_summary.json'))['paired']
        for m in ('qwen2.5-3b', 'llama3.1-8b', 'qwen3-8b'):
            if m in isum:
                c = isum[m]['lock_acc']; npair += 1; nsig += c[2] < 0; worst = min(worst, c[0])
    words = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve']
    num('lockSig', words[nsig]); num('lockPairs', words[npair]); num('lockWorst', f3(-worst, 2))
    for d in ('cub', 'sun', 'awa2'):
        p = base/f'results_v2_{d}'/'instruction_audit.json'
        if p.exists():
            x = json.load(open(p))
            if 'llama3.1-8b|upsample|dist' in x:
                e, dd = x['llama3.1-8b|upsample|expand'], x['llama3.1-8b|upsample|dist']
                D = {'cub': 'Cub', 'sun': 'Sun', 'awa2': 'Awa'}[d]
                num(f'up{D}Internal', f3(e['internal'])); num(f'up{D}TargetE', f3(e['target'])); num(f'up{D}TargetD', f3(dd['target']))
                isum = json.load(open(base/f'results_v2_{d}'/'image_summary.json'))['arms']
                if 'llama3.1-8b_upsample_dist' in isum:
                    num(f'up{D}CloseE', pct(isum['llama3.1-8b_upsample_expand']['closure'][0]))
                    num(f'up{D}CloseD', pct(isum['llama3.1-8b_upsample_dist']['closure'][0]))
    ia = json.load(open(V2/'instruction_audit.json'))
    L = []
    rows = [('qwen2.5-3b', 'population', 'Qwen2.5-3B', 'pop.'), ('qwen2.5-3b', 'upsample', 'Qwen2.5-3B', 'upsam.'),
            ('llama3.1-8b', 'population', 'Llama-3.1-8B', 'pop.'), ('llama3.1-8b', 'upsample', 'Llama-3.1-8B', 'upsam.'),
            ('qwen3-8b', 'population', 'Qwen3-8B', 'pop.'), ('qwen3-14b', 'population', 'Qwen3-14B', 'pop.')]
    for m, ins, n, ilab in rows:
        if f'{m}|{ins}|dist' not in ia:
            continue
        e, d = ia[f'{m}|{ins}|expand'], ia[f'{m}|{ins}|dist']
        arr = lambda x, k: np.array([r[k] for r in x['rows']])
        dt, df = ci(arr(d, 'target')-arr(e, 'target')), ci(arr(d, 'fidelity')-arr(e, 'fidelity'))
        bold = lambda c, x: f'\\textbf{{{x}}}' if c[2] < 0 else x
        isz = json.load(open(V2/'instr_size_images.json'))
        key = f'{m}_upsample' if ins == 'upsample' else m
        if f'{key}_dist' in isz:
            ce, cd, sig = isz[f'{key}_expand']['closure'][0], isz[f'{key}_dist']['closure'][0], isz[f'{key}|paired_ex'][2] < 0
        elif f'{m}_dist' in IMGCLOSE:
            ce, cd, sig = IMGCLOSE[f'{m}_expand'], IMGCLOSE[f'{m}_dist'], IMGSIG[m]
        else:
            ce = None
        img = '--' if ce is None else f"{pct(ce)} $\\to$ " + (f"\\textbf{{{pct(cd)}}}" if sig else pct(cd))
        if not (ins == 'population' and m in ('qwen2.5-3b', 'llama3.1-8b', 'qwen3-8b')):
            L.append(f"{n} & {ilab} & {100*ia[f'{m}|{ins}|reject']:.0f} & {f3(e['internal'])} $\\to$ {f3(d['internal'])} & "
                     f"{f3(e['target'])} $\\to$ {bold(dt, f3(d['target']))} & {f3(e['fidelity'])} $\\to$ {bold(df, f3(d['fidelity']))} & {img}\\\\")
        t = {'qwen2.5-3b': 'Qwen', 'llama3.1-8b': 'Llama', 'qwen3-8b': 'QwenThree', 'qwen3-14b': 'QwenFourteen'}[m] + ('Up' if ins == 'upsample' else 'Pop')
        num(f'ins{t}Internal', f3(e['internal'])); num(f'ins{t}Reject', f"{100*ia[f'{m}|{ins}|reject']:.0f}")
        num(f'ins{t}TargetE', f3(e['target'])); num(f'ins{t}TargetD', f3(d['target']))
    ft_p = V2/'freetext_summary.json'
    if ft_p.exists():
        ft = json.load(open(ft_p))
        pe, pd = ft['plans']['expand'], ft['plans']['dist']
        prp = ft['paired']['plan_dist_minus_expand']
        bold = lambda c, x: f'\\textbf{{{x}}}' if c[2] < 0 else x
        img = (f"{pct(ft['images']['raw']['closure'][0])} $\\to$ " +
               bold(ft['paired']['dist_minus_raw']['exlci3'], pct(ft['images']['dist']['closure'][0])))
        L.append(f"Llama-3.1-8B & free-text$^\\ddagger$ & {100*ft['parse_reject_rate']:.0f} & "
                 f"{f3(pe['internal'][0])} $\\to$ {f3(pd['internal'][0])} & "
                 f"{f3(pe['target'][0])} $\\to$ {bold(prp['target'], f3(pd['target'][0]))} & "
                 f"{f3(pe['fid'][0])} $\\to$ {bold(prp['fid'], f3(pd['fid'][0]))} & {img}\\\\")
    (P/'tables/tab_instr.tex').write_text('\n'.join(L)+'\n')
    api_rows()


def api_rows():
    """C9: proprietary planners (API) appended to the instruction/size table, plus matched-n macros (api_compare.json)."""
    f = V2/'api_compare.json'
    if not f.exists():
        return
    a = json.load(open(f)); L = ['\\midrule']
    for m, n, t in (('gpt-5.4-mini', 'GPT-5.4-mini', 'Gpt'), ('claude-haiku-4-5', 'Claude Haiku 4.5', 'Haiku')):
        e, d, pr = a['plans'][f'{m}_expand'], a['plans'][f'{m}_dist'], a['paired'][m]
        st = a[f'stats_{m}']; rej = 100*st['rejected']/st['calls']
        sig = lambda c: c[2] < 0  # paired interval of dist - expand entirely below zero
        bold = lambda s, x: f'\\textbf{{{x}}}' if s else x
        im = a['images'].get(f'{m}_expand'), a['images'].get(f'{m}_dist')
        img = '--' if None in im else (f"{pct(im[0]['closure'][0])} $\\to$ " +
                                       bold(sig(pr['img_exlci3']), pct(im[1]['closure'][0])))
        L.append(f"{n}$^\\dagger$ & pop. & {rej:.0f} & {f3(e['internal'][0])} $\\to$ {f3(d['internal'][0])} & "
                 f"{f3(e['target'][0])} $\\to$ {bold(sig(pr['plan_target']), f3(d['target'][0]))} & "
                 f"{f3(e['fid'])} $\\to$ {bold(sig(pr['plan_fid']), f3(d['fid']))} & {img}\\\\")
        num(f'api{t}Internal', f3(e['internal'][0])); num(f'api{t}TargetE', f3(e['target'][0])); num(f'api{t}TargetD', f3(d['target'][0]))
        num(f'api{t}Distinct', f"{a['diversity'][m]['distinct_states']:.1f}"); num(f'api{t}Entropy', f"{a['diversity'][m]['entropy_bits']:.2f}")
        if None not in im:
            num(f'api{t}CloseE', pct(im[0]['closure'][0])); num(f'api{t}CloseD', pct(im[1]['closure'][0]))
            num(f'api{t}LockDiff', fci(pr['img_lock']))
        num(f'api{t}Calls', f"{st['calls']:,}".replace(',', '{,}'))
    for m, t in (('qwen2.5-3b', 'Qwen'), ('llama3.1-8b', 'Llama'), ('qwen3-8b', 'QwenThree')):
        num(f'apiRef{t}Internal', f3(a['plans'][f'{m}_expand']['internal'][0]))
        num(f'apiRef{t}Distinct', f"{a['diversity'][m]['distinct_states']:.1f}"); num(f'apiRef{t}Entropy', f"{a['diversity'][m]['entropy_bits']:.2f}")
    with open(P/'tables/tab_instr.tex', 'a') as fh:
        fh.write('\n'.join(L)+'\n')


def baselines(img_data=None):
    """Same-information baselines (same_info_baselines.json, plan level, m=10) and their images (open LLMs, 500 per stream).
    One row per planner: target ExLCI3 / fidelity / teacher fit for unconditional-MLE, pooled-MLE and ours; image closure."""
    b = json.load(open(V2/'same_info_baselines.json'))
    names = (('qwen2.5-3b', 'Qwen2.5-3B', 'Qwen'), ('llama3.1-8b', 'Llama-3.1-8B', 'Llama'), ('qwen3-8b', 'Qwen3-8B', 'QwenThree'),
             ('gpt-5.4-mini', 'GPT-5.4-mini', 'Gpt'), ('claude-haiku-4-5', 'Haiku 4.5', 'Haiku'))
    img_data = img_data or {}
    D = img_data.get('direct') or audit_images.per_edge('sdxl-turbo', 'direct')
    O = img_data.get('oracle') or audit_images.per_edge('sdxl-turbo', 'oracle')
    def closure(arm):
        d = img_data.get(arm) if arm in img_data else RS_IMG(arm)
        if d is None:
            return None
        e = sorted(set(d) & set(D) & set(O))
        A, Dd, Oo = (np.array([x[i]['exlci3'] for i in e]) for x in (d, D, O))
        return 1-(A.mean()-Oo.mean())/(Dd.mean()-Oo.mean()), A, e
    L = []
    best = lambda vals: [f'\\textbf{{{f3(v)}}}' if v == min(vals) else f3(v) for v in vals]
    for m, n, t in names:
        r = [b.get(f'{m}|{a}|m10') for a in ('uncond', 'pooled', 'ours')]
        if None in r:
            continue
        cells = best([x['fidelity_tv3'] for x in r]) + best([x['teacher_tv3'] for x in r[1:]])
        api = m in ('gpt-5.4-mini', 'claude-haiku-4-5')  # API arms are rendered at 100 per stream only (api_compare)
        cl = [None]*3 if api else [closure(f'{m}-uncond_dist'), closure(f'{m}-pooled_dist'), closure(f'{m}_dist')]
        if None not in cl[1:]:
            p_v, o_v = cl[1][0], cl[2][0]
            img = (f"\\textbf{{{pct(p_v)}}} & {pct(o_v)}" if p_v >= o_v else f"{pct(p_v)} & \\textbf{{{pct(o_v)}}}")
        else:
            img = ' & '.join('--' if c is None else pct(c[0]) for c in cl[1:])
        L.append(f'{n} & ' + ' & '.join(cells) + f' & {img}\\\\')
        for a, x in zip(('Uncond', 'Pooled', 'Ours'), r):
            num(f'bl{t}{a}Target', f3(x['target_exlci3'])); num(f'bl{t}{a}Fid', f3(x['fidelity_tv3']))
            num(f'bl{t}{a}Teacher', f3(x['teacher_tv3']))
        for a, c in zip(('Uncond', 'Pooled', 'Ours'), cl):
            if c is not None:
                num(f'bl{t}{a}Close', pct(c[0]))
        if cl[1] is not None and cl[2] is not None and cl[1][2] == cl[2][2]:
            num(f'bl{t}PooledMinusOursImg', fci(ci(cl[1][1]-cl[2][1])))
    # Compatible-teacher rows from query_bias_control.json (visual proof of Prop. 3 inside Table 3)
    qb_p = V2/'query_bias_control.json'
    if qb_p.exists():
        qb = json.load(open(qb_p))
        comp_rows = []
        for src, label, has_img in (('oracle', 'Oracle ($q^\\star$)', True), ('anyorder', 'Any-order net', False)):
            r = [qb.get(f'{src}|{a}|m10') for a in ('uncond', 'pooled', 'ours')]
            if None in r:
                continue
            # Bold the better of Pool. vs Ours on query-based fitting (and Unc. if strictly best)
            fids = [x['fidelity_tv3'] for x in r]
            f_min = min(fids)
            fid_cells = [f'\\textbf{{{f3(v)}}}' if abs(v - f_min) < 5e-4 else f3(v) for v in fids]
            tea_cells = best([x['teacher_tv3'] for x in r[1:]]) if all('teacher_tv3' in x for x in r[1:]) else ['--', '--']
            if has_img:
                cl_p, cl_o = closure('oracle-pooled_dist'), closure('oracle-ours_dist')
                if cl_p is not None and cl_o is not None:
                    p_v, o_v = cl_p[0], cl_o[0]
                    img = (f"\\textbf{{{pct(p_v)}}} & {pct(o_v)}" if p_v > o_v else f"{pct(p_v)} & \\textbf{{{pct(o_v)}}}")
                    num('qbOraclePoolClose', pct(p_v)); num('qbOracleOursClose', pct(o_v))
                    num('qbOracleImgDiffEx', fci(ci(cl_o[1]-cl_p[1])))
                    # Also realized image fidelity TV3 comparison
                    dp, do = RS_IMG('oracle-pooled_dist'), RS_IMG('oracle-ours_dist')
                    ee = sorted(set(dp) & set(do))
                    num('qbOraclePoolImgFid', f3(np.mean([dp[i]['fidelity_tv3'] for i in ee])))
                    num('qbOracleOursImgFid', f3(np.mean([do[i]['fidelity_tv3'] for i in ee])))
                else:
                    img = '-- & --'
            else:
                img = '-- & --'
            comp_rows.append(f'{label} & ' + ' & '.join(fid_cells + tea_cells) + f' & {img}\\\\')
        if comp_rows:
            L.append('\\midrule')
            L.extend(comp_rows)
    (P/'tables/tab_baselines.tex').write_text('\n'.join(L)+'\n')


def RS_IMG(arm):
    d = V2/f'img_sdxl-turbo_{arm}'
    if not d.exists() or len(list(d.glob('edge*.npz'))) < 64:
        return None
    return audit_images.per_edge('sdxl-turbo', arm)


def audit_checks():
    """Estimator calibration on known families, diversity of plans, and the ignore-request collapse control."""
    c = json.load(open(V2/'estimator_calibration.json'))
    comp = [v['exlci'] for k, v in c.items() if '|compatible|' in k]
    num('calCompMax', f3(max(abs(x) for x in comp)))
    num('calRawMin', f3(min(v['raw'] for k, v in c.items() if '|compatible|' in k)))
    num('calRawMax', f3(max(v['raw'] for k, v in c.items() if '|compatible|' in k)))
    e = c['tau3.0|incompatible_s1.0|n500']; num('calIncEst', f3(e['exlci'])); num('calIncTrue', f3(e['true']))
    assert all(v['exlci'] <= v['true'] + 1e-9 for k, v in c.items() if 'incompatible' in k)
    d = json.load(open(V2/'diversity_collapse.json'))
    for m, t in (('qwen2.5-3b', 'Qwen'), ('llama3.1-8b', 'Llama'), ('qwen3-8b', 'QwenThree')):
        num(f'div{t}E', f"{d['diversity'][f'{m}_expand']['distinct_states']:.0f}")
        num(f'div{t}D', f"{d['diversity'][f'{m}_dist']['distinct_states']:.0f}")
    num('divOracle', f"{d['diversity']['oracle']['distinct_states']:.0f}")
    num('collapseEx', f3(d['collapse']['target_exlci3'])); num('collapseLock', pct(d['collapse']['lock']))


def second_reader():
    """C7/C8 macros (second_reader_renderer.json): VLM oracle on the same images, FLUX.1-schnell renders."""
    f = V2/'second_reader_renderer.json'
    if not f.exists():
        return
    r = json.load(open(f))
    num('srEdges', str(r['edges'])); num('srN', str(r['n_per_stream']))
    for k, t in (('vlm', 'Vlm'), ('vlm_clip', 'VlmClip'), ('flux', 'Flux'), ('sdxl', 'Sdxl')):
        if k not in r:
            continue
        A = r[k]['arms']
        for a, s in (('llama3.1-8b_expand', 'E'), ('llama3.1-8b_dist', 'D'), ('pcd_data', 'Pcd')):
            if a in A:
                num(f'sr{t}Close{s}', pct(A[a]['closure'][0]))
        num(f'sr{t}DirectEx', f3(A['direct']['exlci3'][0])); num(f'sr{t}OracleEx', f3(A['oracle']['exlci3'][0]))
        if 'pcd_data' in A:
            num(f'sr{t}PcdEx', f3(A['pcd_data']['exlci3'][0]))
        if r[k].get('paired'):
            num(f'sr{t}Diff', fci(r[k]['paired']['exlci3'])); num(f'sr{t}FidDiff', fci(r[k]['paired']['fid']))
    if 'reader_agreement' in r:
        ag = r['reader_agreement']
        num('srAgreeMean', f"{np.mean(list(ag.values())):.2f}".lstrip('0'))
        num('srAgreeHigh', str(sum(v >= .9 for v in ag.values())))
        low = sorted(ag, key=ag.get)[:3]
        num('srAgreeLow', ', '.join(f"{x.replace('_', ' ').lower()} ({ag[x]:.2f})".replace('0.', '.') for x in low))
        num('srImages', f"{r['reader_images']:,}".replace(',', '{,}'))


def query_bias():
    """Query-selection bias control (query_bias_control.json): why -log q(a_S) is needed."""
    f = V2/'query_bias_control.json'
    if not f.exists():
        return
    q = json.load(open(f))
    for src, t in (('oracle', 'Oracle'), ('anyorder', 'Any')):
        for a, s in (('ours', 'Ours'), ('pooled', 'Pool')):
            r = q.get(f'{src}|{a}|m10')
            if r:
                num(f'qb{t}{s}Fid', f3(r['fidelity_tv3']))
                num(f'qb{t}{s}Ex', f3(r['target_exlci3']))
                num(f'qb{t}{s}Marg', f3(r['marginal_mae']))
    for a, s in (('ours', 'Ours'), ('pooled', 'Pool')):
        r = q.get(f'llama3.1-8b_skew|{a}|m10')
        if r:
            num(f'qbSkew{s}Teacher', f3(r['teacher_tv3']))
            num(f'qbSkew{s}Fid', f3(r['fidelity_tv3']))


def downstream_study():
    """Downstream synthetic-data classifier study (downstream_study.json, 64 test pairs)."""
    f = V2/'downstream_study.json'
    if not f.exists():
        return
    d = json.load(open(f))
    for mode, mp in (('plans', 'Plan'), ('images', 'Img')):
        arms = d.get(mode, {})
        for a, t in (('direct', 'Direct'), ('qwen2.5-3b_expand', 'QwenE'), ('qwen2.5-3b_dist', 'QwenD'),
                     ('llama3.1-8b_expand', 'LlamaE'), ('llama3.1-8b_dist', 'LlamaD'),
                     ('qwen3-8b_expand', 'QwenThreeE'), ('qwen3-8b_dist', 'QwenThreeD'),
                     ('pcd_data', 'Pcd'), ('oracle', 'Oracle')):
            if a in arms:
                s = arms[a]['summary']
                num(f'ds{mp}{t}Flip', pct(s['ex_flip'][0], 1))
                num(f'ds{mp}{t}Shift', f3(s['ex_shift'][0]))
                num(f'ds{mp}{t}Bacc', f3(s['real_bacc'][0]))
                num(f'ds{mp}{t}Brier', f3(s['real_brier'][0]))
        for m, t in (('qwen2.5-3b', 'Qwen'), ('llama3.1-8b', 'Llama'), ('qwen3-8b', 'QwenThree')):
            pr = d.get('paired', {}).get(mode, {}).get(m)
            if pr:
                num(f'ds{mp}{t}DiffFlip', fci(pr['ex_flip']))
                num(f'ds{mp}{t}DiffShift', fci(pr['ex_shift']))
                num(f'ds{mp}{t}DiffBacc', fci(pr['real_bacc']))


def freetext_study():
    """Unconstrained free-text prompt upsampling study (freetext_summary.json, 250 per stream, 64 test pairs)."""
    f = V2/'freetext_summary.json'
    if not f.exists():
        return
    r = json.load(open(f))
    num('ftReject', f"{100*r['parse_reject_rate']:.1f}")
    num('ftIntE', f3(r['plans']['expand']['internal'][0]))
    num('ftIntD', f3(r['plans']['dist']['internal'][0]))
    num('ftTgtE', f3(r['plans']['expand']['target'][0]))
    num('ftTgtD', f3(r['plans']['dist']['target'][0]))
    num('ftFidE', f3(r['plans']['expand']['fid'][0]))
    num('ftFidD', f3(r['plans']['dist']['fid'][0]))
    for a, t in (('raw', 'Raw'), ('expand', 'Exp'), ('dist', 'Dist')):
        if a in r.get('images', {}):
            num(f'ftImg{t}Ex', f3(r['images'][a]['exlci3'][0]))
            num(f'ftImg{t}Close', pct(r['images'][a]['closure'][0]))
            num(f'ftImg{t}Fid', f3(r['images'][a]['fidelity_tv3'][0]))
            num(f'ftImg{t}Lock', f3(r['images'][a]['lock_acc'][0]))
    for k, t in (('dist_minus_raw', 'DistMinusRaw'), ('dist_minus_expand', 'DistMinusExp')):
        if k in r.get('paired', {}):
            c = r['paired'][k]['exlci3']
            hi = f3(c[2], 4) if (c[2] < 0 and abs(c[2]) < 0.001) else f3(c[2], 3)
            num(f'ftImg{t}Ex', f'{f3(c[0], 3)} [{f3(c[1], 3)}, {hi}]')


def vision_study():
    """True vision-model downstream classifier & CLIP-FD quality (vision_downstream_quality.json)."""
    f = V2/'vision_downstream_quality.json'
    if not f.exists():
        return
    r = json.load(open(f))
    num('visEdges', str(r['edges'])); num('visN', str(r['n_per_stream']))
    for arm, t in (('direct', 'Direct'), ('llama3.1-8b_expand', 'LlamaE'), ('llama3.1-8b_dist', 'LlamaD'), ('oracle', 'Oracle')):
        if arm in r.get('quality', {}):
            num(f'vis{t}Cfd', f"{r['quality'][arm]['clip_fd_x100']:.2f}")
            num(f'vis{t}Cos', f3(r['quality'][arm]['cond_mean_cos'][0]))
        for mode, mp in (('downstream_declared', 'Decl'), ('downstream_oracle_label', 'Orac')):
            if arm in r.get(mode, {}):
                s = r[mode][arm]['summary']
                num(f'vis{mp}{t}Flip', pct(s['ex_flip'][0], 1))
                num(f'vis{mp}{t}Shift', f3(s['ex_shift'][0]))
                num(f'vis{mp}{t}Bacc', f3(s['real_bacc'][0]))
                num(f'vis{mp}{t}Brier', f3(s['real_brier'][0]))
    for mode, mp in (('declared', 'Decl'), ('oracle_label', 'Orac')):
        pr = r.get('paired', {}).get(mode)
        if pr:
            num(f'vis{mp}DiffFlip', fci(pr['ex_flip']))
            num(f'vis{mp}DiffShift', fci(pr['ex_shift']))
            num(f'vis{mp}DiffBacc', fci(pr['real_bacc']))
            num(f'vis{mp}DiffBrier', fci(pr['real_brier']))


def main():
    plan_rows, plan_per = plan_level()
    img_rows, data, common = image_level()
    main_table(plan_per, data, common); ablation_main()
    ablation(); eight_attribute(); appendix(); projection_order(); attribute_errors(); ablation_table2(); domains_and_instructions(); second_reader(); baselines(data); audit_checks(); query_bias(); downstream_study(); freetext_study(); vision_study()
    ra = json.load(open(V2/'reliable_attr_audit.json'))
    num('relAttrs', ', '.join(n.replace('Wearing_', '').replace('_', ' ').lower() for n in ra['reliable']))
    num('relN', str(len(ra['reliable'])))
    for m, t in (('qwen2.5-3b', 'Qwen'), ('llama3.1-8b', 'Llama'), ('qwen3-8b', 'QwenThree')):
        num(f'rel{t}Diff', fci(ra['dist_minus_expand'][m]))
    for a, t in (('direct', 'Direct'), ('pcd_data', 'Pcd'), ('oracle', 'Oracle')):
        num(f'rel{t}Ex', f3(ra['exlci3_reliable'][a][0]))
    rec, spe = np.array(ra['recall']), np.array(ra['specificity'])
    num('relLipstick', f"{rec[ATTRS.index('Wearing_Lipstick')]:.2f}/{spe[ATTRS.index('Wearing_Lipstick')]:.2f}")
    num('relBlack', f"{rec[ATTRS.index('Black_Hair')]:.2f}")
    num('relGray', f"{rec[ATTRS.index('Gray_Hair')]:.2f}")
    pc = json.load(open(V2/'planning_cost.json'))
    num('costMix', f"{pc['mixture_s_per_state_cpu']*1e6:.2f}")
    num('costLlama', f"{pc['llama3.1-8b_s_per_state']:.2f}"); num('costQwen', f"{pc['qwen2.5-3b_s_per_state']:.2f}")
    num('costQwenThree', f"{pc['qwen3-8b_s_per_state']:.2f}")
    num('costRatio', f"{pc['llama3.1-8b_s_per_state']/pc['mixture_s_per_state_cpu']/1e5:.0f}")
    figures(img_rows, plan_rows, data, common)
    num('K', str(len(ATTRS))); num('States', f'{2**len(ATTRS):,}'.replace(',', '{,}'))
    (P/'numbers.tex').write_text('% generated by scripts/make_paper_assets.py -- do not edit\n' +
                                 ''.join(f'\\newcommand{{\\n{k}}}{{{v}}}\n' for k, v in sorted(NUM.items())))
    print(len(NUM), 'numbers;', 'image edges', NUM['imgEdges'])


if __name__ == '__main__':
    main()
