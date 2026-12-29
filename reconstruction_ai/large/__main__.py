"""Commands for the large dataset, in the order of GUIDE.md. Every command can be stopped and started again.

  python -B -m reconstruction_ai.large COMMAND ...      (COMMAND -h shows its options)"""
import argparse
import json
from pathlib import Path
import sys

from .core import RESULTS as core_results, Guard, Stop, frozen_file, load_settings, now, places, read_json, save_json


def show(v): print(json.dumps(v, indent=1, default=str)[:6000])


def options():
    p = argparse.ArgumentParser(prog='reconstruction_ai.large', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); s = p.add_subparsers(dest='command', required=True)
    def add(name, text): q = s.add_parser(name, help=text, description=text); q.add_argument('dataset', nargs='?', help='dataset folder (default: TRAXIS-ai/plates in data_folder of settings.json)'); q.add_argument('--folder', help='where models and labels go (default: DATASET-work)'); q.add_argument('--results', help='where small result files go (default: TRAXIS-ai/results, or reconstruction_ai/large/results if a dataset folder is given)'); q.add_argument('--set', nargs='*', action='extend', default=[], metavar='NAME=VALUE', help='change settings, for tests: training.steps=100'); return q
    q = add('ready', 'checks this computer: GPU, all files, labels, healthy data, glue'); q.add_argument('--unseen-parts', metavar='FOLDER', help='folder with the glue parts of the plates with unseen hole sizes')
    q = add('convert', 'adds finished simulations to a dataset'); q.add_argument('--plates', help="folder with the simulator's plate files (default: TRAXIS-dataset)"); q.add_argument('--healthy', nargs='+', help="the simulator's healthy_response.npz (default: the one ready finds), or the folders of the healthy runs with P1 and P2 sending"); q.add_argument('--parts', help='folder with the glue parts (default: TRAXIS-extras/glue_parts)'); q.add_argument('--unseen-sizes', action='store_true', help='takes the plates with unseen hole sizes (unseen_sizes in settings.json); name the folder of their glue parts with --parts'); q.add_argument('--no-glue', action='store_true', help='a dataset without glue differences'); q.add_argument('--tag', help='short name of this delivery, part of the plate names (default: main, or unseen)'); q.add_argument('--manifest', help='or: manifest.json of plate_recordings')
    q = add('check', 'checks every plate'); q.add_argument('--fast', action='store_true', help='without checksums')
    q = add('split', 'divides the plates by defect places into five parts; old plates keep their part'); q.add_argument('--preview', action='store_true', help='only show the result, save nothing')
    add('speed', 'measures time and GPU memory of a few training steps with different sizes')
    q = add('more-plates', 'do more plates help? 25, 50 and 100 percent of the training plates: prints a proposal; trains only with --approved'); q.add_argument('--approved', action='store_true', help='only after the user agreed to the proposal')
    q = add('compare-position', 'before the trial: should PZT positions be estimated from the signals? Four short trainings: prints the plan and the time; trains only with --approved'); q.add_argument('--approved', action='store_true', help='only after the user agreed to the plan')
    add('trial', 'at most 8 short trainings on the first 100-200 plates, then freezes the settings')
    q = add('compare-c', 'after the trial: the settings it chose with and without group C, two seeds each, with a fixed rule; then freezes the choice. Prints the plan; trains only with --approved'); q.add_argument('--approved', action='store_true', help='only after the user agreed to the plan')
    q = add('compare-healthy', 'healthy scan of another plate, none, or of the same plate: prints a proposal; trains only with --approved'); q.add_argument('--approved', action='store_true', help='only after the user agreed to the proposal')
    q = add('train', 'the one long training of the reconstruction AI, with the frozen settings'); q.add_argument('--name', default='reconstruction'); q.add_argument('--stop-after', type=int, help='stop at this step on purpose (test)'); q.add_argument('--on', help='switch on exactly these groups instead of using the frozen settings, for example ABC (test)')
    q = add('adaptive', 'the adaptive AI: prepare, speed (only measures time), labels, train, compare'); q.add_argument('step', choices=('prepare', 'speed', 'labels', 'train', 'compare')); q.add_argument('--models', nargs='+', help='reconstruction models (default: FOLDER/reconstruction.pt)'); q.add_argument('--limit', type=int, help='only so many label files of each behaviour (test)'); q.add_argument('--epochs', type=int)
    q.add_argument('--seed', type=int, default=0, help='train: 0 is the main result; others only show how much is luck')
    q = add('real-plates', "tests the finished reconstruction AI on simulated copies of the user's real plates (never for training or choosing)"); q.add_argument('--plates', required=True); q.add_argument('--parts', required=True); q.add_argument('--healthy', nargs='+'); q.add_argument('--draws', type=int, default=500); q.add_argument('--models', nargs='+')
    q = add('final-test', 'both AIs once on the final test plates'); q.add_argument('--models', nargs='+'); return p


def value(v):
    try: return json.loads(v)
    except ValueError: return v


def go(a):
    from . import store
    s = load_settings(**{k: value(v) for k, v in (q.split('=', 1) for q in a.set)}); at = places(s)
    if a.command == 'ready': from .ready import ready; sys.exit(0 if ready(s, a.unseen_parts) else 1)
    if a.dataset is None: a.dataset = str(at['dataset']); a.results = a.results or str(at['work']/'results')
    folder = Path(a.folder or a.dataset.rstrip('/\\')+'-work'); S = lambda: store.Store(a.dataset); work = lambda name, set_=s: Guard(set_, name, Path(a.results)/'gpu_ledger.jsonl' if a.results else None)
    if a.command == 'convert':
        if a.manifest: return show(store.convert_manifest(a.dataset, a.manifest))
        healthy = a.healthy or [p for p in at['healthy'] if p.exists()][:1]
        if not healthy: raise SystemExit(f"the healthy data is missing: copy healthy_response.npz to {at['healthy'][0]}, or name it with --healthy")
        if a.unseen_sizes and not (a.parts or a.no_glue): raise SystemExit('name the folder with the glue parts of these plates: --parts FOLDER')
        return show(store.convert_plates(a.dataset, a.plates or at['unseen' if a.unseen_sizes else 'plates'], healthy, a.tag or ('unseen' if a.unseen_sizes else 'main'), None if a.no_glue else a.parts or at['parts']))
    if a.command == 'check': return show(store.check(a.dataset, s, a.fast))
    if a.command == 'split': return show(store.split(a.dataset, s, a.preview))
    if a.command == 'speed':
        from .speed import speed
        with work('speed') as g: speed(a.dataset, s, folder, g); return
    if a.command == 'more-plates':
        from .more_plates import compare, proposal
        if frozen_file(folder).exists(): f = read_json(frozen_file(folder))['settings']; f.update({k: s[k] for k in ('more_plates', 'speed', 'limits')}); s = f
        else: print('No frozen settings yet: the trial should come first. These are the settings of settings.json.')
        show(proposal(S(), s, folder))
        if not a.approved: return print('PROPOSAL ONLY: nothing was trained. It needs approval; then add --approved.')
        with work('more plates') as g: return print('written:', compare(a.dataset, s, folder, g, a.results))
    if a.command == 'compare-healthy':
        from .healthy import compare, proposal
        p = proposal(S(), s); show(p)
        if not a.approved: return print('PROPOSAL ONLY: nothing was trained. It needs approval; then add --approved.')
        if not p['enough']: raise SystemExit(f"at least {s['healthy_comparison']['fewest_plates']} plates are needed")
        with work('compare healthy scans') as g: return print('written:', compare(a.dataset, s, folder, g, a.results))
    if a.command == 'compare-position':
        from .compare_position import compare, possible, proposal
        possible(s, folder); p = proposal(S(), s, folder, Path(a.results)/'gpu_ledger.jsonl' if a.results else None); show(p)
        if not p['fits']: print('DOES NOT FIT: all trainings together need more than the GPU-hour limit. Nothing was changed; tell the user.')
        if not a.approved: return print('PLAN ONLY: nothing was trained. It needs approval; then add --approved.')
        with work('compare position') as g: return print('written:', compare(a.dataset, s, folder, g, a.results))
    if a.command == 'trial':
        from .trial import trial
        with work('trial') as g: return trial(a.dataset, s, folder, g, results_folder=a.results, steps=s['trial']['steps'])
    if a.command == 'compare-c':
        from .group_c import compare
        if not a.approved: return compare(a.dataset, folder, results_folder=a.results, approved=False)
        with work('compare group C') as g: return print('written:', compare(a.dataset, folder, g, a.results))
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
    if a.command == 'real-plates':
        from .real_plates import test
        with work('real plates') as g: return test(a.dataset, a.plates, a.healthy or [p for p in at['healthy'] if p.exists()][:1], a.parts, models[0], Path(a.results or core_results), g, a.draws)
    from . import adaptive as ad
    if not all(m.exists() for m in models): raise SystemExit(f'model missing: {models}; train the reconstruction AI first')
    way = s['adaptive']['folder']; out = Path(a.results or core_results); out = out if way == 'adaptive' else out/way          # the first round (normal conditions) lies directly in results
    with work(f'{way.replace("_", " ")} {getattr(a, "step", "final test")}') as g:
        from .fit import load_model
        used = load_model(models[0])[2]['settings']; used['adaptive'] = s['adaptive']; used['limits'] = s['limits']; out.mkdir(parents=True, exist_ok=True); u = ad.Setup(a.dataset, models, used, folder/way, g, out)
        if a.command == 'adaptive':
            if a.step == 'prepare': return ad.prepare(u)
            if a.step == 'speed': r = ad.speed(u, a.limit or 8); save_json(u.results/'adaptive_speed.json', r); return show(r)
            if a.step == 'labels': return show(ad.labels(u, a.limit))
            if a.step == 'train': return ad.train(u, ad.name_of(a.seed), a.seed, a.epochs)
            r = ad.compare(u, 'adaptive_checking', seeds=s['adaptive']['seeds'][1:]); save_json(u.results/'adaptive_checking.json', r); return show(r)
        seen = folder/'final_test.json'
        if seen.exists(): raise SystemExit(f'the final test was already done: {seen}')
        if not (u.folder/'selector.pt').exists(): raise SystemExit('train the adaptive AI first, so the final test plates are opened only once')
        ad.methods(u)                                                  # stops here if a list or seed is missing, before the plates are opened
        from .examples import CASES, HEALTHY_CASES, STRESS, position_checks
        from .score import healthy_table, holes, judge, judge_healthy, shape_table, show_holes, table
        if u.S.new_shapes()[0]: store.need_unseen(u.S, at['unseen'], s['unseen_sizes']['count'])
        P = u.pool('final_test', final=True); save_json(folder/'final_test_opened.json', dict(opened=now(), plates=P.ids)); rows = judge(u.link.models, u.link.prep, P, used, (*CASES, STRESS, *position_checks(used)), draws=2, guard=g); healthy = judge_healthy(u.link.models, u.link.prep, P, used, 'final_test', guard=g, cases=(*HEALTHY_CASES, *position_checks(used))); r = dict(kind=u.S.info['label'], healthy_scan=used['healthy_scan']['mode'], holes=holes(rows, used['trial']), maps=table(rows, used['trial']), known_and_new_shapes=shape_table(rows, *u.S.new_shapes(), used['trial']), healthy_scans=healthy_table(healthy), per_plate=rows, per_healthy_scan=healthy, adaptive=ad.compare(u, 'final_test', final=True)); save_json(seen, r); save_json(u.results/'final_test.json', r); show_holes([h for h in r['holes'] if h['senders'] == 'all'], 'FINAL TEST, '+r['kind']); show({k: r[k] for k in ('known_and_new_shapes', 'healthy_scans', 'adaptive')})


if __name__ == '__main__':
    try: go(options().parse_args())
    except Stop as e: print('PAUSED:', e, '- start the same command again to continue', file=sys.stderr); sys.exit(75)
