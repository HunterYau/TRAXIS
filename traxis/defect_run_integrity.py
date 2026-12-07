"""Setup/recovery validation only; no physical updates or GPU arithmetic."""
import hashlib,json
import numpy as np


def positive_spectrum(certificate):
    value=float(certificate['lambda_upper_s2'])
    if not np.isfinite(value) or value<=0:
        raise ArithmeticError('STABILITY FAILED: positive finite spectral bound required; no propagation')
    return value


def temporal_step(receipt,default):
    value=float(receipt.get('H_s',default))
    if not np.isfinite(value) or value<=0:
        raise ArithmeticError('STABILITY FAILED: positive finite temporal receipt step required')
    return value


def checkpoint_data(data,*,fingerprint,n,steps,ports):
    """Validate already-copied arrays before restoration or atomic publication."""
    values={key:np.asarray(data[key]) for key in ('u','old','trace','completed','elapsed_s','fingerprint')}
    count=values['completed'].item();elapsed=values['elapsed_s'].item()
    if isinstance(count,bool) or not isinstance(count,int) or not 0<=count<=steps:
        raise ValueError('Checkpoint completed-step count is outside the simulation grid')
    if not np.isfinite(elapsed) or elapsed<0:raise ValueError('Invalid checkpoint elapsed time')
    if str(values['fingerprint'].item())!=fingerprint:raise ValueError('Checkpoint solver fingerprint differs')
    for key,shape in (('u',(n,1)),('old',(n,1)),('trace',(steps+1,ports))):
        a=values[key]
        if a.dtype!=np.float64 or a.shape!=shape:raise ValueError('Checkpoint FP64 buffer shape differs: '+key)
        if not np.isfinite(a).all():raise ArithmeticError('Nonfinite checkpoint state: '+key+'; previous checkpoint preserved')
    return values


def case_digest(row):
    return hashlib.sha256(json.dumps(row,sort_keys=True,allow_nan=False).encode()).hexdigest()


def stamp_cases(state):
    state['case_receipts']={r['mesh']:case_digest(r) for r in state['cases']}
    return state


def validate_cases(cfg,state,*,complete=True):
    rows=state['cases'];ids=[r['mesh'] for r in rows];expected=[m['id'] for m in cfg['meshes']]
    if (complete and ids!=expected) or (not complete and (len(ids)>len(expected) or ids!=expected[:len(ids)])):
        raise ValueError('Prepared mesh rows must match the exact ordered two-run schedule')
    if state.get('case_receipts')!={r['mesh']:case_digest(r) for r in rows}:
        raise ValueError('Preparation case receipt checksum mismatch')
