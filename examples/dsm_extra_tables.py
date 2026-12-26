"""Step 1 of the extra plates: the 20 x 2.0 table again as a proof, then the 8 new tables: build, check, C4/C7/C8, install. The same command continues. Needs the environment with mkl.

  python -m examples.dsm_extra_tables [workers]        log: outputs/extra_tables/, results: E1700_tables.json
"""
import json
import subprocess
import sys
import time

from examples import dsm_dataset_json as dj, dsm_dataset_plate as dp, dsm_data as dd

PROOF = (20, 2.); LIMIT = 1e-5; HOURS = 7.; WORSE = 3.; IN_USE = 8.78e-4; LOG = dd.ROOT/'outputs/extra_tables'; OUT = dj.RES/'E1700_tables.json'; C4 = dd.ROOT/'docs/research-results/dataset-step2/tables_v7/C4_C7_C8_g1800.json'
CODE = "import json, sys; from examples.dataset_step2_tables_queue import t_C4_C7_C8 as t; print('RESULT '+json.dumps(t(1, shapes=[(json.loads(sys.argv[1]), float(sys.argv[2]))], label='_g1800')[0]))"


def call(name, *a):
    """Own process per command, output to its log. (exit code, text)."""
    r = subprocess.run([sys.executable, '-u', '-W', 'ignore', *map(str, a)], cwd=dd.ROOT, stdout=open(LOG/f'{name}.log', 'a'), stderr=subprocess.STDOUT); return r.returncode, (LOG/f'{name}.log').read_text()


def last_json(t): return json.JSONDecoder().raw_decode(t[t.rindex('\n{') + 1 if '\n{' in t else t.index('{'):])[0]


def c4(n, D, d):
    keep = C4.read_bytes() if C4.exists() else None; c, s = call(n+'_c4', '-c', CODE, json.dumps(D), d); m = json.loads(C4.read_text())[0]['C4'] if c == 0 else None
    if keep is not None: C4.write_bytes(keep)                                                          # the earlier record stays as it was
    elif C4.exists(): C4.unlink()
    if c: return None
    q = json.loads([l for l in s.splitlines() if l.startswith('RESULT ')][-1][7:]); return dict(C4=q['C4'], C4_median=m['median'], C4_absolute=m['worst_abs_rel_freq_max'], C7=q['C7'], C8=q['C8'])


def one(D, d, workers):
    n = f'D{D:g}_d{d:g}'; t = time.time(); c, _ = call(n+'_build', '-m', 'examples.dsm_table_build', 'build', D, d, workers); r = dict(size=[D, d], build_min=(time.time()-t)/60)
    if c: return dict(r, ok=False, why=f'build ended with code {c}')
    c, s = call(n+'_check', '-m', 'examples.dsm_table_build', 'check', D, d)
    if c: return dict(r, ok=False, why='check failed')
    k = last_json(s); r.update(N=k['N'], orders=k['orders'], n_freqs=k['n_freqs'], max_residual=k['max_residual'], fallbacks=k['fallbacks'], tail=max(k['tail_rel'].values())); q = c4(n, D, d)
    return dict(r, **q, ok=True, why='') if q else dict(r, ok=False, why='C4/C7/C8 failed')


def judge(r, ref):
    """Existing limits: residual 1e-9, C4 1e-3, C7 flag 1e-2. 'Clearly worse than the rebuilt 20 x 2.0' (rule of 2026-12-25, changed AFTER the first new table, 25 x 1.4: before, C4 worst had to be
    within 3 x that of 20 x 2.0, 5.7e-5; that is one entry of about 70,000, and the 40 x 2.0 table in use has 8.8e-4): median C4 error, C7 and C8 within 3 x those of 20 x 2.0; worst C4 entry not above that of the
    40 x 2.0 table in use; worst absolute C4 difference at most 1e-4 of the largest entry (0.01 %, 1/50 of the smallest limit used for signals)."""
    b = [f'{k} {r[k]:.1e} above {v:g}' for k, v in dict(max_residual=1e-9, C4=min(1e-3, IN_USE), C7=1e-2, C4_absolute=1e-4).items() if not r[k] <= v]; return b+[f'{k} {r[k]:.1e}, more than {WORSE:g} x {ref[k]:.1e} of 20 x 2.0' for k in ('C4_median', 'C7', 'C8') if not r[k] <= WORSE*ref[k]]


def judge_old(r, ref):
    """The first version of 'clearly worse', for the report only: C4, C7 and C8 within 3 x those of 20 x 2.0."""
    b = [f'{k} {r[k]:.1e} above {v:g}' for k, v in dict(max_residual=1e-9, C4=1e-3, C7=1e-2).items() if not r[k] <= v]; return b+[f'{k} {r[k]:.1e}, more than 3 x {ref[k]:.1e} of 20 x 2.0' for k in ('C4', 'C7', 'C8') if not r[k] <= 3*max(ref[k], 1e-6)]


def project(r): return {k: dict(value=r[k], limit=v, passed=bool(r[k] <= v)) for k, v in dict(max_residual=1e-9, C4=1e-3, C7=1e-2).items()}


def main(workers=16):
    LOG.mkdir(parents=True, exist_ok=True); S = json.loads(OUT.read_text()) if OUT.exists() else dict(started=time.time(), tables={}); say = lambda s: print(time.strftime('%H:%M:%S'), s, flush=True); save = lambda: OUT.write_text(json.dumps(S, indent=1)); save()
    if not S.get('proof', {}).get('passed'):
        r = one(*PROOF, workers)
        if r['ok']: c, s = call('D20_d2_compare', '-m', 'examples.dsm_table_build', 'compare', *PROOF); r['largest_difference'] = last_json(s)['largest_difference'] if not c else None; r['passed'] = not c and r['largest_difference'] <= LIMIT and not judge(r, r)
        else: r['passed'] = False
        S['proof'] = r; save(); say(f'PROOF {"PASSED" if r["passed"] else "FAILED"}: {r}')
        if not r['passed']: return 1
    if 'C4_median' not in S['proof']: S['proof'].update(c4('D20_d2', *PROOF)); save()
    for D, d in dp.NEW_SIZES:
        n = f'{D:g} x {d:g}'
        if 'corrected_rule' in S['tables'].get(n, {}): continue                                          # every table is judged by the same rule, also those installed before it was corrected
        if (D, d) in dp.RESERVED: raise SystemExit('reserved')
        if time.time()-S['started'] > HOURS*3600 and n not in S['tables']: say(f'{n}: not started, {HOURS:g} hours are over'); S['tables'][n] = dict(installed=False, why='not started: 7 hours over'); save(); continue
        first = S['tables'].get(n, {}).get('build_min'); r = one(D, d, workers); r['build_min'] = max(first or 0., r['build_min']); bad = judge(r, S['proof']) if r['ok'] else [r['why']]; r['installed'] = False
        if r['ok']: r.update(project_checks=project(r), old_rule=judge_old(r, S['proof']) or 'passed', corrected_rule=bad or 'passed')
        there = dp.table_path(D, d)
        if there.exists() and bad:                                                                     # installed under the old rule, fails the corrected one: moved aside, not deleted
            (LOG/'not_used').mkdir(exist_ok=True); there.rename(LOG/'not_used'/there.name)
        if there.exists(): r['installed'] = True
        elif not bad:
            c, s = call(f'D{D:g}_d{d:g}_install', '-m', 'examples.dsm_table_build', 'install', D, d); r['installed'] = c == 0 and dp.table_path(D, d).exists(); bad = [] if r['installed'] else ['install failed']
        r['why'] = '; '.join(bad); S['tables'][n] = r; save(); say(f'{n}: {"INSTALLED" if r["installed"] else "NOT USED: "+r["why"]} {r}')
    say('step 1 done'); return 0


if __name__ == '__main__': sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 16))
