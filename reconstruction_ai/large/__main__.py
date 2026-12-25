"""Commands for the large dataset, in the order of GUIDE.md. Every command can be stopped and started again.

  python -B -m reconstruction_ai.large COMMAND ...      (COMMAND -h shows its options)"""
import argparse
import json
from pathlib import Path
import sys

from .core import Guard, Stop, frozen_file, load_settings, now, read_json, save_json

HEALTHY = ['E:/TRAXIS Project Outputs/dsm-thin-maps/thin_P1', 'E:/TRAXIS Project Outputs/dsm-thin-maps/thin_P2']


def show(v): print(json.dumps(v, indent=1, default=str)[:6000])


def options():
    p = argparse.ArgumentParser(prog='reconstruction_ai.large', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); s = p.add_subparsers(dest='command', required=True)
    def add(name, text): q = s.add_parser(name, help=text, description=text); q.add_argument('dataset', help='dataset folder'); q.add_argument('--folder', help='where models and labels go (default: DATASET-work)'); q.add_argument('--results', help='where small result files go (default: reconstruction_ai/large/results)'); q.add_argument('--set', nargs='*', default=[], metavar='NAME=VALUE', help='change settings, for tests: training.steps=100'); return q
    q = add('convert', 'adds finished simulations to a dataset'); q.add_argument('--plates', help="folder with the simulator's plate files (.npz)"); q.add_argument('--healthy', nargs='+', default=HEALTHY, help='folders of the healthy runs with P1 and P2 sending'); q.add_argument('--tag', help='short name of this delivery, part of the plate names'); q.add_argument('--manifest', help='or: manifest.json of plate_recordings')
    q = add('check', 'checks every plate'); q.add_argument('--fast', action='store_true', help='without checksums')
    q = add('split', 'divides the plates by defect places into five parts; old plates keep their part'); q.add_argument('--preview', action='store_true', help='only show the result, save nothing')
    add('trial', 'at most 8 short trainings on the first 100-200 plates, then freezes the settings')
    q = add('compare-healthy', 'healthy scan of another plate, none, or of the same plate: prints a proposal; trains only with --approved'); q.add_argument('--approved', action='store_true', help='only after the user agreed to the proposal')
    q = add('train', 'the one long training of the reconstruction AI, with the frozen settings'); q.add_argument('--name', default='reconstruction'); q.add_argument('--stop-after', type=int, help='stop at this step on purpose (test)'); q.add_argument('--on', help='switch on exactly these groups instead of using the frozen settings, for example ABC (test)')
    q = add('adaptive', 'the adaptive AI: prepare, labels, train, compare'); q.add_argument('step', choices=('prepare', 'labels', 'train', 'compare')); q.add_argument('--models', nargs='+', help='reconstruction models (default: FOLDER/reconstruction.pt)'); q.add_argument('--limit', type=int, help='stop after so many label files (test)'); q.add_argument('--epochs', type=int)
    q = add('final-test', 'both AIs once on the final test plates'); q.add_argument('--models', nargs='+'); return p


def value(v):
    try: return json.loads(v)
    except ValueError: return v


def go(a):
    from . import store
    folder = Path(a.folder or a.dataset.rstrip('/\\')+'-work'); s = load_settings(**{k: value(v) for k, v in (q.split('=', 1) for q in a.set)}); S = lambda: store.Store(a.dataset); work = lambda name, set_=s: Guard(set_, name, Path(a.results)/'gpu_ledger.jsonl' if a.results else None)
    if a.command == 'convert':
        if bool(a.plates) == bool(a.manifest): raise SystemExit('give either --plates or --manifest')
        if a.plates and not a.tag: raise SystemExit('--tag is needed, for example --tag first')
        return show(store.convert_plates(a.dataset, a.plates, a.healthy, a.tag) if a.plates else store.convert_manifest(a.dataset, a.manifest))
    if a.command == 'check': return show(store.check(a.dataset, s, a.fast))
    if a.command == 'split': return show(store.split(a.dataset, s, a.preview))
    if a.command == 'compare-healthy':
        from .healthy import compare, proposal
        p = proposal(S(), s); show(p)
        if not a.approved: return print('PROPOSAL ONLY: nothing was trained. It needs approval; then add --approved.')
        if not p['enough']: raise SystemExit(f"at least {s['healthy_comparison']['fewest_plates']} plates are needed")
        with work('compare healthy scans') as g: return print('written:', compare(a.dataset, s, folder, g, a.results))
    if a.command == 'trial':
        from .trial import trial
        with work('trial') as g: return trial(a.dataset, s, folder, g, results_folder=a.results, steps=s['trial']['steps'])
    models = [Path(m) for m in getattr(a, 'models', None) or [folder/'reconstruction.pt']]
    if a.command == 'train':
        from .core import need_always_on, switched
        from .fit import train
        if a.on is None:
            if not frozen_file(folder).exists(): raise SystemExit('no frozen settings: run the trial first')
            s = read_json(frozen_file(folder))['settings']
            for q in a.set: k, v = q.split('=', 1); way = k.split('.'); d = s; [d := d[w] for w in way[:-1]]; d[way[-1]] = value(v)
            need_always_on(s)
        else: s = switched(s, a.on.upper())
        with work(f'train {a.name}', s) as g: return print('finished model:', train(a.dataset, s, a.name, folder, g, limit_steps=a.stop_after, results=a.results))
    from . import adaptive as ad
    if not all(m.exists() for m in models): raise SystemExit(f'model missing: {models}; train the reconstruction AI first')
    with work(f'adaptive {getattr(a, "step", "final test")}') as g:
        from .fit import load_model
        used = load_model(models[0])[2]['settings']; used['adaptive'] = s['adaptive']; used['limits'] = s['limits']; u = ad.Setup(a.dataset, models, used, folder/'adaptive', g, a.results)
        if a.command == 'adaptive':
            if a.step == 'prepare': return ad.prepare(u)
            if a.step == 'labels': return show(ad.labels(u, a.limit))
            if a.step == 'train': return ad.train(u, epochs=a.epochs)
            r = ad.compare(u, 'adaptive_checking'); save_json(u.results/'adaptive_checking.json', r); return show(r)
        seen = folder/'final_test.json'
        if seen.exists(): raise SystemExit(f'the final test was already done: {seen}')
        if not (u.folder/'selector.pt').exists(): raise SystemExit('train the adaptive AI first, so the final test plates are opened only once')
        from .score import healthy_table, holes, judge, judge_healthy, shape_table, show_holes, table
        P = u.pool('final_test', final=True); save_json(folder/'final_test_opened.json', dict(opened=now(), plates=P.ids)); rows = judge(u.link.models, u.link.prep, P, used, ('normal', 'real life', 'one broken recording', 'one missing PZT'), draws=2, guard=g); healthy = judge_healthy(u.link.models, u.link.prep, P, used, 'final_test', guard=g); r = dict(kind=u.S.info['label'], healthy_scan=used['healthy_scan']['mode'], holes=holes(rows, used['trial']), maps=table(rows, used['trial']), known_and_new_shapes=shape_table(rows, *u.S.new_shapes(), used['trial']), healthy_scans=healthy_table(healthy), per_plate=rows, per_healthy_scan=healthy, adaptive=ad.compare(u, 'final_test', final=True)); save_json(seen, r); save_json(u.results/'final_test.json', r); show_holes([h for h in r['holes'] if h['senders'] == 'all'], 'FINAL TEST, '+r['kind']); show({k: r[k] for k in ('known_and_new_shapes', 'healthy_scans', 'adaptive')})


if __name__ == '__main__':
    try: go(options().parse_args())
    except Stop as e: print('PAUSED:', e, '- start the same command again to continue', file=sys.stderr); sys.exit(75)
