"""Per-run coupled time-step guard (new module, Step 5 prerequisite).

Every run (and every randomizer sample) computes the central-difference stable step of ITS OWN assembled operator
(host + PZT bodies + bond springs + adhesive mass, i.e. exactly the operator that will be stepped) and runs at
    dt = safety * dt_stable            (policy 'adjust', or no requested dt), or
    the requested dt if it is <= safety * dt_stable, else an error (policy 'raise').
A requested dt above the limit is never run as is.

dt_stable comes from the operator's power iteration (`slab.stable_dt`, which already carries a 1.02 margin on the
eigenvalue). An unconverged power iteration typically underestimates lambda_max, i.e. overestimates dt_stable; the
check runs it twice (n and 2n iterations) and uses the smaller step, and the safety factor (default 0.9, from
configs/randomizer.json 'time_step_safety_factor') covers the remaining error.
Bond dashpots use the centred form (stable for any C >= 0) and mass-proportional frame damping does not lower the CD
limit, so the undamped K/M limit is the relevant one.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SAFETY = .9


class UnstableStepError(RuntimeError):
    pass


def default_safety():
    try: return float(json.loads((ROOT/'configs/randomizer.json').read_text(encoding='utf-8')).get('time_step_safety_factor', DEFAULT_SAFETY))
    except (OSError, ValueError): return DEFAULT_SAFETY


def coupled_step(slab, requested_dt=None, *, safety=None, policy='adjust', iterations=200, log=print):
    """Return (dt, report). slab: anything with stable_dt(iterations) on its full coupled operator
    (traxis.sparse_pzt.SparseCoupledSlab). policy: 'adjust' (lower dt to the limit) or 'raise'."""
    if policy not in ('adjust', 'raise'): raise ValueError('policy must be adjust or raise')
    safety = default_safety() if safety is None else float(safety)
    if not 0 < safety <= 1: raise ValueError('safety factor must be in (0, 1]')
    a, b = slab.stable_dt(iterations), slab.stable_dt(2*iterations); stable = min(a, b); limit = safety*stable
    rep = dict(stable_dt_s=stable, stable_dt_iterations={str(iterations): a, str(2*iterations): b}, safety=safety,
               limit_dt_s=limit, requested_dt_s=requested_dt, policy=policy)
    if requested_dt is None: dt, rep['action'] = limit, 'computed'
    elif requested_dt <= limit: dt, rep['action'] = float(requested_dt), 'accepted'
    elif policy == 'raise':
        raise UnstableStepError(f'requested dt {requested_dt*1e9:.4f} ns exceeds {safety} x coupled stable step '
                                f'{stable*1e9:.4f} ns = {limit*1e9:.4f} ns')
    else: dt, rep['action'] = limit, 'adjusted'
    rep['dt_s'] = dt
    if log: log(f"time step: stable {stable*1e9:.4f} ns, limit {limit*1e9:.4f} ns (x{safety}), "
                f"requested {'-' if requested_dt is None else f'{requested_dt*1e9:.4f} ns'} -> {dt*1e9:.4f} ns ({rep['action']})")
    return dt, rep


def steps_for(duration_s, dt):
    """Number of steps covering duration_s at dt (records stay the same physical length when dt is adjusted)."""
    import math
    return int(math.ceil(duration_s/dt - 1e-9))
