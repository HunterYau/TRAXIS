"""Optional exact forcing lift for bounded, consistently massed components."""
from types import SimpleNamespace
import time
import numpy as np


def lift_boundary_source(action, acceleration, acceleration_second, observation, direct=0.):
    """Runtime-ready exact source lift, requiring one operator action at setup.

    q''+Aq=a0*s+a2*s''; q=w+a2*s gives w''+Aw=(a0-Aa2)*s.
    No mass lumping, source fit, or neglected acceleration is involved. The
    supplied a0/a2 must already use the SAME consistent mass inverse.
    Reconstruction is q=w+a2*s and voltage=obs@w+direct_lifted*s.
    This opt-in adapter is not installed in any production runner.
    """
    a0=np.asarray(acceleration);a2=np.asarray(acceleration_second);obs=np.asarray(observation)
    if a0.shape!=a2.shape or not 0<a0.shape[0]<=1600:
        raise ValueError('Matching bounded component source vectors required')
    if not all(np.isfinite(x).all() for x in (a0,a2,obs)):
        raise ValueError('Finite physical source and observation required')
    if any(x.dtype not in (np.dtype('float64'),np.dtype('complex128')) for x in (a0,a2,obs)):
        raise TypeError('FP64 real/complex source vectors required')
    tick=time.perf_counter();value=a0-action(a2)
    return SimpleNamespace(acceleration=value,displacement_lift=a2.copy(),
        direct_observation=direct+obs@a2,preprocessing_s=time.perf_counter()-tick,
        exact_change_of_variables=True)
