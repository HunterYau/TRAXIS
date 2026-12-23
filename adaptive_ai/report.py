"""Plots and step-by-step examples from saved results. CPU only for the plots.

  python -B -m adaptive_ai.report plots         (version 1)
  python -B -m adaptive_ai.report plots_v2      (version 2)
  python -B -m adaptive_ai.report examples      (replays a few finished test scans to draw their maps; uses the GPU briefly)"""
import json
import sys

import numpy as np

from .setup import HERE, build_options, load_config

OUT = HERE/'results/plots'; ORDER = ['oracle', 'selector', 'uncertainty rule', 'fixed list', 'same start, then random', 'random without reverses', 'random']
COLOR = dict(zip(ORDER, ['#7f7f7f', '#d1495b', '#2e6f95', '#66a182', '#edae49', '#8d6a9f', '#b9b4c7']))


def plt():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as p; p.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 130}); return p


def plots():
    p = plt(); OUT.mkdir(parents=True, exist_ok=True); s = json.loads((HERE/'results/final_test.json').read_text()); m = json.loads((HERE/'results/final_mismatch_test.json').read_text()); n = np.arange(1, 31)
    f, ax = p.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for a, d, title in ((ax[0], s['damaged'], 'Damaged test plates'), (ax[1], s['healthy'], 'Healthy test plates'), (ax[2], m['damaged'], 'Mismatch test (different physics)')):
        for k in ORDER:
            if k in d: a.plot(n, d[k]['curve'][:30], color=COLOR[k], lw=2.2 if k == 'selector' else 1.4, ls='--' if k == 'oracle' else '-', label=k+(' (cheats)' if k == 'oracle' else ''))
        a.set_title(title); a.set_xlabel('measurements'); a.grid(alpha=.25)
    ax[0].set_ylabel('map score (1 = perfect)'); f.suptitle('Practice world only, not real plates', fontsize=9); f.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=8, ncol=7, loc='lower center'); f.tight_layout(rect=(0, .07, 1, 1)); f.savefig(OUT/'score_by_count.png'); p.close(f)
    f, ax = p.subplots(1, 4, figsize=(13, 3.4))
    for a, k in zip(ax, ('one', 'two', 'three')):
        for q in ORDER:
            if q in s[k]: a.plot(n, s[k][q]['curve'][:30], color=COLOR[q], ls='--' if q == 'oracle' else '-', label=q)
        a.set_title(f'{k} defect{"s" if k != "one" else ""}'); a.set_ylim(0, 1); a.set_xlabel('measurements'); a.grid(alpha=.25)
    for q in ORDER: ax[3].plot(n, s['damaged'][q]['success_rate_by_count'], color=COLOR[q], ls='--' if q == 'oracle' else '-', label=q)
    ax[3].set_title('share of scans meeting all targets'); ax[3].set_xlabel('measurements'); ax[3].grid(alpha=.25); f.legend(*ax[3].get_legend_handles_labels(), frameon=False, fontsize=8, ncol=7, loc='lower center'); ax[0].set_ylabel('map score'); f.tight_layout(rect=(0, .08, 1, 1)); f.savefig(OUT/'by_defect_count_and_targets.png'); p.close(f)
    d = s['damaged']; f, ax = p.subplots(1, 2, figsize=(11, 3.6)); names = [k for k in ORDER if k in d and 'random without reverses' in d[k].get('versus', {})]
    for i, k in enumerate(names): v = d[k]['versus']['random without reverses']; ax[0].errorbar(v['difference'], i, xerr=[[v['difference']-v['low']], [v['high']-v['difference']]], fmt='o', color=COLOR[k], capsize=3)
    ax[0].axvline(0, color='k', lw=.8); ax[0].set_yticks(range(len(names)), names); ax[0].invert_yaxis(); ax[0].set_title('average score, counts 1-30, minus random without reverses\n(95% interval across plates)', fontsize=8.5)
    keys = list(next(iter(d.values()))['errors_average']); x = np.arange(len(keys)); show = [k for k in ('selector', 'uncertainty rule', 'fixed list', 'random without reverses') if k in d]
    for i, k in enumerate(show): ax[1].bar(x+(i-1.5)*.2, [d[k]['errors_average'][q] for q in keys], .2, color=COLOR[k], label=k)
    ax[1].set_xticks(x, [q.replace('_', '\n') for q in keys]); ax[1].set_title('each error on its own (lower is better), average over counts 1-30', fontsize=8.5); ax[1].set_ylim(0, 1); ax[1].legend(frameon=False, fontsize=7, ncol=4, loc='upper center'); f.tight_layout(); f.savefig(OUT/'differences_and_errors.png'); p.close(f)
    f, ax = p.subplots(1, 2, figsize=(11, 3.4)); c = s['choices']; fr = list(next(iter(c.values()))['frequency_share']); names = [k for k in ORDER if k in c]
    for i, q in enumerate(fr): ax[0].bar(np.arange(len(names)), [c[k]['frequency_share'][q] for k in names], bottom=[sum(c[k]['frequency_share'][r] for r in fr[:i]) for k in names], color=p.cm.viridis(i/4.5), label=q)
    ax[0].set_xticks(range(len(names)), [k.replace(' ', '\n') for k in names], fontsize=6.5); ax[0].legend(frameon=False, fontsize=7, ncol=5, loc='upper center', bbox_to_anchor=(.5, 1.16)); top = c['selector']['top_pairs']; ax[1].barh(list(top), list(top.values()), color=COLOR['selector']); ax[1].invert_yaxis(); ax[1].set_title('pairs the selector picks most (share of its choices)', fontsize=8.5); f.tight_layout(); f.savefig(OUT/'choices.png'); p.close(f); print('plots written')


BLUE, ORANGE, AQUA, YELLOW, INK, SOFT = '#257de0', '#f47230', '#00b894', '#f2a600', '#191919', '#666666'
SELECTORS = {'original (version 1)': 'original (version 1)', 'original, reverses blocked': 'original, reverses blocked', 'clean recipe': 'clean recipe (2 DAgger rounds)', 'clean recipe, reverses blocked': 'clean recipe, reverses blocked', 'retrained without reverses': 'retrained without reverses', 'one DAgger round': 'one DAgger round', 'no DAgger': 'no DAgger',
             'no DAgger, same number of points': 'no DAgger, same number of points', 'no symmetry': 'no symmetry', 'no fixed start': 'no fixed start', '2x plates': '2x plates', '4x plates': '4x plates'}


def tidy(a, x=True, y=True):
    a.set_axisbelow(True); a.tick_params(colors=SOFT, length=0); [s.set_color('#d9d9d9') for s in a.spines.values()]
    if x: a.grid(axis='x', color='#ececec', lw=.8)
    if y: a.grid(axis='y', color='#ececec', lw=.8)


def plots_v2():
    p = plt(); OUT.mkdir(parents=True, exist_ok=True); load = lambda n: json.loads((HERE/f'results/{n}.json').read_text()); n = np.arange(1, 31)
    # 1. every selector version on validation plates: seeds, their mean, the averaged selector
    v = load('followup_validation'); f, ax = p.subplots(1, 2, figsize=(11, 4.9), sharey=True); names = list(SELECTORS)
    for a, key, get, title in ((ax[0], 'seeds', lambda r: r['main'], 'Average score, 1-30 measurements'), (ax[1], 'seeds_at_50', lambda r: r['at']['50'], 'Score at 50 measurements')):
        for i, k in enumerate(names):
            r = v['selectors'][k]; a.plot(r[key], [i]*3, 'o', ms=5, color=BLUE, alpha=.4, mec='none', label='one seed' if not i else None); a.plot([get(r['mean_of_seeds'])]*2, [i-.32, i+.32], color=BLUE, lw=2.4, label='mean of 3 seeds' if not i else None); a.plot(get(r['averaged_selector']), i, 'D', ms=5.5, color=ORANGE, mec='white', mew=.8, label='the three averaged into one' if not i else None)
        a.axvline(get(v['other_methods']['uncertainty rule']), color=SOFT, lw=1.2, label='uncertainty rule (learned part removed)'); a.set_title(title, fontsize=9.5, loc='left'); tidy(a, y=False)
    ax[0].set_yticks(range(len(names)), [SELECTORS[k] for k in names]); ax[0].invert_yaxis(); f.suptitle('Selector versions on 120 damaged validation plates (practice world). The scale does not start at 0.', fontsize=9, color=SOFT); f.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=8, ncol=4, loc='lower center'); f.tight_layout(rect=(0, .05, 1, 1)); f.savefig(OUT/'v2_selector_versions.png'); p.close(f)
    # 2. why the targets are missed
    t = load('targets'); f, ax = p.subplots(1, 3, figsize=(12, 3.9), sharey=True); lines = (('normal signals', 'normal signals', BLUE), ('no random noise', 'no random noise', ORANGE), ('no plate differences', 'no plate differences', AQUA), ('neither', 'neither of the two', YELLOW))
    for a, k, title in zip(ax, ('normal list', 'true layouts added to the list', 'best fit'), ('Normal reconstructor', 'True layouts added to its list (cheats)', 'No list: free fit from the truth (cheats)')):
        for s, label, c in lines: r = t[f'{k}, {s}']; a.plot(range(len(r['counts'])), np.array(r['damaged']['all targets'])*100, 'o-', ms=5, lw=2, color=c, mec='white', mew=.8, label=label, clip_on=False)
        a.set_xticks(range(7), r['counts']); a.set_title(title, fontsize=9.5, loc='left'); a.set_xlabel('measurements (uneven steps)'); a.set_ylim(0, 100); tidy(a, x=False)
    ax[0].set_ylabel('plates meeting all targets (%)'); f.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=8, ncol=4, loc='lower center'); f.tight_layout(rect=(0, .07, 1, 1)); f.savefig(OUT/'v2_why_targets_are_missed.png'); p.close(f)
    # 3. the new final test
    if not (HERE/'results/final_v2_test.json').exists(): return print('plots written (no final test yet)')
    d = load('final_v2_test')['damaged']; f, ax = p.subplots(1, 2, figsize=(12, 4.2), gridspec_kw=dict(width_ratios=[1.25, 1]))
    for k, label, c, w, s in (('oracle', 'oracle (cheats)', SOFT, 1.4, '--'), ('selector', 'final selector', BLUE, 2.6, '-'), ('original selector', 'original selector', ORANGE, 1.8, '-'), ('fixed list', 'fixed list', AQUA, 1.8, '-'), ('uncertainty rule', 'uncertainty rule', YELLOW, 1.8, '-'), ('random without reverses', 'random without reverses', '#a8a8a8', 1.8, '-')): ax[0].plot(n, d[k]['curve'][:30], color=c, lw=w, ls=s, label=label)
    ax[0].set_xlabel('measurements'); ax[0].set_ylabel('map score (1 = perfect)'); ax[0].set_ylim(0, .8); ax[0].legend(frameon=False, fontsize=8, ncol=2, loc='lower right'); ax[0].set_title('New final test, damaged practice plates', fontsize=9.5, loc='left', pad=12); tidy(ax[0], x=False); names = ('original selector', 'fixed list', 'uncertainty rule', 'same start, then random', 'random without reverses')
    for i, k in enumerate(names): q = d['selector']['versus'][k]; ax[1].errorbar(q['difference'], i, xerr=[[q['difference']-q['low']], [q['high']-q['difference']]], fmt='o', ms=6, color=BLUE, capsize=3); ax[1].annotate(f"{q['difference']:+.4f}", (q['high'], i), xytext=(6, 0), textcoords='offset points', va='center', fontsize=8, color=INK)
    ax[1].axvline(0, color=INK, lw=.8); ax[1].set_yticks(range(len(names)), ['minus '+k for k in names]); ax[1].invert_yaxis(); ax[1].margins(x=.12); ax[1].set_title('Lead of the final selector, average over 1-30 (95% interval)', fontsize=9.5, loc='left', pad=12); tidy(ax[1], y=False); f.tight_layout(); f.savefig(OUT/'v2_final_test.png'); p.close(f); print('plots written')


def examples(count=3):
    """Replays the saved choices of selector and rule for one 1-, 2- and 3-defect test plate (the first of each kind, fixed in advance)."""
    from .engine import Scans
    from .guard import Guard
    from .compare import read
    from .train import RUNS
    from .world import Bank, make_split, recordings
    cfg = load_config(); opt = build_options(cfg); plates = make_split(cfg, opt, 'test'); picks = [next(p for p in plates if len(p.defects) == k) for k in (1, 2, 3)]; runs = [r for r in read(RUNS/'final/test') if r['method'] in ('selector', 'uncertainty rule') and r['view'] == 'normal' and r['draw'] == 0]; p = plt(); OUT.mkdir(parents=True, exist_ok=True); text = []
    with Guard(cfg, 'example pictures') as g:
        bank = Bank(cfg, 'cuda', opt)
        for pl in picks[:count]:
            f, ax = p.subplots(2, 5, figsize=(12, 5.6)); y = recordings(cfg, opt, pl, 'test-0')
            for row, m in zip(ax, ('selector', 'uncertainty rule')):
                r = next(q for q in runs if q['plate'] == pl.id and q['method'] == m); s = Scans(bank, [pl], y[None]); text.append(dict(plate=pl.id, method=m, true_defects=np.round(pl.defects, 1).tolist(), first_12=[opt.name(int(o)) for o in r['options'][:12]]))
                for k in range(21):
                    if k in (3, 5, 8, 12, 20):
                        a = row[(3, 5, 8, 12, 20).index(k)]; a.imshow(s.maps()['probability'][0].cpu().numpy(), origin='lower', extent=(0, 500, 0, 500), vmin=0, vmax=1, cmap='magma')
                        for d in pl.defects: a.add_patch(p.Circle(d[:2], d[2]/2, fill=False, ec='#4fd1c5', lw=1.2))
                        a.scatter(*opt.sensors.T, s=6, c='w'); a.set_xticks([]); a.set_yticks([]); a.set_title(f'{m}, {k}', fontsize=8)
                        if k < 20: o = int(r['options'][k]); a.plot(*zip(opt.sensors[opt.tx[o]], opt.sensors[opt.rx[o]]), color='w', lw=.8, ls=':')
                    s.acquire([r['options'][k]]); g.check()
            f.suptitle(f'{pl.id}: defect probability after 3, 5, 8, 12, 20 measurements. Circles = true defects, dotted = next measurement', fontsize=8.5); f.tight_layout(); f.savefig(OUT/f'example_{pl.id}.png'); p.close(f)
    (HERE/'results/examples.json').write_text(json.dumps(text, indent=1)); print('examples written')


if __name__ == '__main__': dict(plots=plots, plots_v2=plots_v2, examples=examples)[sys.argv[1]]()
