"""Conservative algebraic support planning only; no production scheduling.

No physical-speed cutoff or amplitude tolerance is used. Every input support
and every consistent-mass/electrical block dependency must be supplied.
"""
import numpy as np
from scipy import sparse


class AlgebraicSupport:
    def __init__(self,stiffness_pattern,mass_blocks=(),electrical_blocks=()):
        self.K=sparse.csr_matrix(stiffness_pattern,dtype=bool).copy()
        self.K.eliminate_zeros();self.n=self.K.shape[0]
        if self.K.shape!=(self.n,self.n):raise ValueError('Square dependency graph required')
        self.mass_blocks=tuple(np.asarray(b,dtype=int) for b in mass_blocks)
        self.electrical_blocks=tuple(np.asarray(b,dtype=int) for b in electrical_blocks)
        for b in (*self.mass_blocks,*self.electrical_blocks):
            if b.ndim!=1 or np.any(b<0) or np.any(b>=self.n):raise ValueError('Invalid dependency block')
    def action(self,support):
        s=np.asarray(support,dtype=bool)
        if s.shape!=(self.n,):raise ValueError('Wrong support shape')
        out=np.asarray(self.K@s).ravel().astype(bool)
        for b in self.electrical_blocks:
            if s[b].any():out[b]=True
        # Closure is essential, including overlapping supports if supplied.
        changed=True
        while changed:
            count=np.count_nonzero(out)
            for b in self.mass_blocks:
                if out[b].any():out[b]=True
            changed=np.count_nonzero(out)!=count
        return out
    def split_step(self,previous,current,load,fine,ratio=2):
        if type(ratio) is not int or not 1<=ratio<=16:raise ValueError('Ratio 1..16 required')
        fine=np.asarray(fine,dtype=bool)
        r=np.asarray(load,dtype=bool)|self.action(current)
        out=np.asarray(previous,dtype=bool)|np.asarray(current,dtype=bool)|r
        # Degree-p effective polynomial uses up to p-1 local actions.
        for _ in range(ratio-1):
            r=self.action(r&fine);out|=r
        return out


def activation_envelope(steps_to_all,record_steps):
    """Even skipping ALL work before activation cannot save more than this."""
    if min(steps_to_all,record_steps)<1:raise ValueError('Positive counts required')
    return dict(maximum_fraction_saved=min(steps_to_all,record_steps)/record_steps,
                qualification='Upper bound for monotone exact-zero activation only; not a physical travel-time cutoff')
