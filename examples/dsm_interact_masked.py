"""C1 (registration of 2026-12-23): masked free-plate interaction of the recesses S1 and S3. NEW module; case (d) is not read.

  python -m examples.dsm_interact_masked
"""
import json
import time

import numpy as np

from examples import dsm_assemble as da, dsm_holdout4_cmp as hc, dsm_later_bounces as lb

SITES = ('S1', 'S3'); NM = da.NMAX+1; VERSION = 'interact-masked-3 (C1c)'


def translations(inp, N):
    """{(s, r): (nb, 3, N+1, 2, N+1, 2)} Graf translations s -> r on orders 0..N, per wave type (dsm_walls.direct_translation,
    all bins at once)."""
    from scipy.special import hankel2
    from traxis import dsm_walls as dw
    nb = len(inp['f']); K = np.asarray(inp['k']).real; out = {}; nu = np.arange(-N, N+1); idx = nu[None, :]-nu[:, None]+2*N; q = np.arange(2*N+1)
    for s, r in (('S1', 'S3'), ('S3', 'S1')):
        d = np.array(hc.POS[r])-np.array(hc.POS[s]); rho, ph = np.hypot(*d), np.arctan2(d[1], d[0]); G = np.zeros((nb, 3, N+1, 2, N+1, 2), complex)
        for i in range(3):
            H = hankel2(q[None, :], K[:, i:i+1]*rho); H = np.concatenate([(H*(-1.)**q)[:, :0:-1], H], 1)*np.exp(1j*np.arange(-2*N, 2*N+1)*ph)
            A = dw._from_exp(i, N).reshape(-1, 2*N+1); B = dw._to_exp(i, N).reshape(2*N+1, -1); G[:, i] = (A@H[:, idx]@B).reshape(nb, N+1, 2, N+1, 2)
        g = dw.direct_translation(hc.POS[s], hc.POS[r], inp['k'][nb//2], N); e = max(np.abs(G[nb//2, i]-g[i]).max()/np.abs(g[i]).max() for i in range(3))
        if e > 1e-10: raise ArithmeticError(f'translation differs from the reference: {e}')
        out[(s, r)] = G
    return out


def decay_clean(T, K, a, floor=1e-11):
    """Amendment C1b.3: entries zero from the first order beyond k a + 1 where the decay slows down (rounding noise)."""
    out = lb.clean_T(T, floor); A = np.abs(T)
    for q in range(len(T)):
        for i in range(3):
            for j in range(3):
                v = A[q, :, j, i]; n0 = int(np.ceil(min(K[q, i], K[q, j])*a+1))+1
                for n in range(n0+1, len(v)):
                    if v[n] == 0: break
                    if v[n-1] < 1e-7 and v[n]*v[n-2] > 2*v[n-1]**2: out[q, n:, j, i] = 0; break
    return out


def system(K, G, T, w, N):
    """Per bin X with x = inc_scaled + X x, x = J_n(k a) a on orders with w > 0, stacked (S1, S3)."""
    from scipy.special import jv
    nb = len(K); m = 6*(N+1); X = np.zeros((nb, 2*m, 2*m), complex); n = np.arange(N+1)
    J = {s: np.where(w[s][:, :N+1] > 0, jv(n[None, :, None], K[:, None, :]*hc.A_SITE[s]), 0.) for s in SITES}
    for (s, r), g in G.items():
        sq = np.sqrt(w[s][:, :N+1]); inv = np.where(J[s] != 0, 1/np.where(J[s] != 0, J[s], 1.), 0.); TT = sq[:, :, :, None]*T[s][:, :N+1]*(sq*inv)[:, :, None, :]
        Y = np.zeros((nb, N+1, 2, 3, N+1, 2, 3), complex)
        for j in range(3): Y[:, :, :, j] = (g[:, j]*J[r][:, :, j][:, :, None, None, None])[..., None]*TT[:, None, None, :, None, j, :]
        a, b = SITES.index(r), SITES.index(s); X[:, a*m:(a+1)*m, b*m:(b+1)*m] = Y.reshape(nb, m, m)
    return X, J


def run():
    t0 = time.time(); inp = hc.inputs(); K = np.asarray(inp['k']).real; nb = len(inp['f']); F = inp['f']; nT = {s: np.array(inp['nT'][s]) for s in SITES}; N = int(max(nT[s].max() for s in SITES)); m = 6*(N+1)
    print('N', N, f'{time.time()-t0:.0f} s', flush=True); T = {s: inp['T'][s]*(np.arange(NM)[None, :, None, None] <= nT[s][:, None, None, None]) for s in SITES}; Tc = {s: decay_clean(T[s], K, hc.A_SITE[s]) for s in SITES}
    G = translations(inp, N); inc = np.concatenate([inp[f'inc_{s}'].sum(1)[:, :N+1].reshape(nb, m) for s in SITES], 1); G_ = lambda s: {q: inp[f'G_{s}_{q}'] for q in hc.RX}; one = np.ones((nb, NM, 3))
    def signals(a, T_, w=None):
        P = {q: 0. for q in hc.RX}; Ps = 0.
        for j, s in enumerate(SITES):
            x = np.zeros((nb, NM, 2, 3), complex); x[:, :N+1] = a[:, j*m:(j+1)*m].reshape(nb, N+1, 2, 3); p, ps = lb.receive(inp, x, T_[s], one if w is None else w[s], G_(s), inp[f'Gs_{s}'])
            P = {q: P[q]+p[q] for q in P}; Ps = Ps+ps
        return lb.series(inp, P, Ps)
    Y0 = signals(inc, T); cfg = {'m4': (T, 4), 'm4_clean': (Tc, 4), 'm6': (Tc, 6), 'm8': (Tc, 8), 'clean_nomask': (Tc, None)}; out = dict(version=VERSION, N=N); Y = {}; A = {}
    for lab, (TT, mg) in cfg.items():
        w = {s: lb.weights(K, mg, a=hc.A_SITE[s]) for s in SITES}; X, J = system(K, G, TT, w, N); js = np.concatenate([np.broadcast_to(J[s][:, :, None, :], (nb, N+1, 2, 3)).reshape(nb, m) for s in SITES], 1)
        rho = np.array([np.sqrt(np.abs(np.linalg.eigvals(x[m:, :m]@x[:m, m:])).max()) for x in X]); xi = js*inc; xs = np.linalg.solve(np.eye(2*m)[None]-X, xi[..., None])[..., 0]; a = np.where(js != 0, (xs-xi)/np.where(js != 0, js, 1.), 0.)
        out[f'radius_{lab}'] = dict(max=float(rho.max()), at_kHz=float(F[rho.argmax()]/1e3), median=float(np.median(rho)), over1=int((rho >= 1).sum()))
        if lab == 'm4':
            y = xi.copy(); ref = np.linalg.norm(xi, axis=1)
            for it in range(200):
                new = xi+(X@y[..., None])[..., 0]; d = (np.linalg.norm(new-y, axis=1)/ref).max(); y = new
                if d < 1e-10: break
            out['iteration'] = dict(steps=it+1, last_increment=float(d), vs_direct=float((np.linalg.norm(y-xs, axis=1)/np.linalg.norm(xs, axis=1)).max()))
        A[lab] = a; Y[lab] = lb.add(Y0, signals(a, TT, w)); print(lab, out[f'radius_{lab}'], f'{time.time()-t0:.0f} s', flush=True)
    t = (np.arange(len(next(iter(Y0.values()))))+1)*inp['dt']; W = t <= 400e-6
    out['interaction_size'] = dict(worst=lb.worst(lb.diff(Y['m4'], Y0), Y['m4'], W), median=float(np.median([lb.ratio(Y['m4'][q]-Y0[q], Y['m4'][q], W) for q in Y0])))
    out['signal_change_vs_m4'] = {lab: lb.worst(lb.diff(Y[lab], Y['m4']), Y['m4'], W) for lab in cfg if lab != 'm4'}
    out['translation'] = rim_check(inp, A['m4']+inc, T, N, K)
    q = out['signal_change_vs_m4']; out['passed'] = dict(convergence=bool(out['radius_m4']['max'] < 1 and out['iteration']['vs_direct'] <= 1e-6), margin=bool(max(q['m6'], q['m8']) <= 5e-3), unmasked=bool(q['clean_nomask'] <= 5e-3),
                                                         translation=bool(max(r['rel'] for r in out['translation']) <= 5e-3))
    out['t_s'] = time.time()-t0; lb.jdump('C1_interaction.json', out); np.savez(lb.OUT/'C1_columns.npz', a=A['m4'], N=N); print(json.dumps(out, indent=1)); return out


def rim_check(inp, a, T, N, K, nth=96):
    """Potential of each wave type scattered by one recess on the rim of the other: direct sum of outgoing waves against the
    masked translated series."""
    from scipy.special import hankel2, jv
    from traxis import dsm_walls as dw
    F = inp['f']; m = 6*(N+1); out = []; th = 2*np.pi*np.arange(nth)/nth; nu = np.arange(-N, N+1)
    for khz in lb.REP_KHZ:
        q = int(np.argmin(np.abs(F-khz*1e3)))
        for s, r in (('S1', 'S3'), ('S3', 'S1')):
            j = SITES.index(s); x = a[q, j*m:(j+1)*m].reshape(N+1, 2, 3); w = lb.weights(K[q:q+1], a=hc.A_SITE[s])[0][:N+1]; sq = np.sqrt(w); b = sq[:, None, :]*np.einsum('nij,nfj->nfi', T[s][q, :N+1], sq[:, None, :]*x)
            g = dw.direct_translation(hc.POS[s], hc.POS[r], inp['k'][q], N); R = hc.A_SITE[r]; p = np.array(hc.POS[r])+R*np.c_[np.cos(th), np.sin(th)]; d = p-np.array(hc.POS[s]); rho, ph = np.hypot(*d.T), np.arctan2(d[:, 1], d[:, 0])
            wr = lb.weights(K[q:q+1], a=R)[0][:N+1]; num = den = 0.
            for i in range(3):
                e = np.einsum('anc,nc->a', dw._to_exp(i, N), b[:, :, i]); u = (e[None]*hankel2(nu[None], K[q, i]*rho[:, None])*np.exp(1j*nu[None]*ph[:, None])).sum(1)
                c = np.einsum('mfnc,nc->mf', g[i], b[:, :, i])*np.sqrt(wr[:, i])[:, None]; ec = regular_exp(c, i, N); v = (ec[None]*jv(nu[None], K[q, i]*R)*np.exp(1j*nu[None]*th[:, None])).sum(1)
                num += np.linalg.norm(u-v)**2*K[q, i]**2; den += np.linalg.norm(u)**2*K[q, i]**2
            out.append(dict(kHz=float(F[q]/1e3), pair=f'{s}->{r}', rel=float(np.sqrt(num/den))))
    return out


def regular_exp(c, i, N):
    """(m, family) regular coefficients -> exponential coefficients of J_mu e^{i mu theta}."""
    from traxis import dsm_walls as dw
    return np.einsum('anc,nc->a', dw._to_exp(i, N), c)


if __name__ == '__main__': run()
