import numpy as np
from scipy.special import hankel2
from examples import dsm_assemble as da, dsm_assemble_walls as aw, dsm_stage5_free as sf
from examples.dataset_step2_axisym import band_weight_v4
da.MAP_V2 = dict(ramp=25e-6, end=sf.WIN); sf.T_SPLIT = 150e-6
R = sf.runs(); run = R['T']; T, _ = da.load_table(); dt = run['dt']
inc = da.fit_position(run, 'B', sf.CENTRE['B'], t_split=sf.T_SPLIT)
W4 = band_weight_v4(aw.BINS)[:, None, None, None]; Pi0 = aw.Trunc(300e-6)
Ms = aw.wall_matrices('free', 'B', 'B')
Tm = np.abs(T).max(axis=3); keep = (Tm >= 1e-6*Tm.reshape(404, -1).max(1)[:, None, None])[:, :, None, :]
kk = aw.wave_k(dt); nn = np.arange(T.shape[1])
with np.errstate(all='ignore'): H = hankel2(nn[None, :, None], kk[:, None, :]*.025)[:, :, None, :]
ok = keep & np.isfinite(H) & (np.abs(H) < 1e200); H = np.where(ok, H, 1.)
Pi = lambda X: np.where(ok, Pi0(X*H)/H, 0.)
db = Pi(da.scatter(T, (W4*inc['coef'].sum(1))[:, None])[:, 0])
def tcontent(x):          # time energy distribution of the ring field (sum over orders/waves)
    from scipy.fft import irfft
    F = np.zeros((1025, x[0].size), complex); F[np.rint(aw.BINS*900e-6).astype(int)] = (x*H).reshape(404, -1)
    y = irfft(F, n=2048, axis=0); e = (np.abs(y)**2).sum(1); t = np.arange(2048)*900/2048
    return [float(e[(t >= a) & (t < b)].sum()/e.sum()) for a, b in ((0, 100), (100, 200), (200, 300), (300, 450), (450, 900))]
for it in range(5):
    a = aw.apply_op(Ms, db); raw = da.scatter(T, a[:, None])[:, 0]; new = Pi(raw)
    gb = np.linalg.norm((new*H).reshape(404, -1), axis=1); g0 = np.linalg.norm((db*H).reshape(404, -1), axis=1)
    print(f'it {it}: |g| {np.linalg.norm(gb):.3e} (prev {np.linalg.norm(g0):.3e}); worst bins', np.argsort(-gb)[:5], 'ratio per-bin max', float((gb/np.maximum(g0, 1e-30*g0.max())).max()))
    print('   time fractions of raw T M b ring field [0-100,100-200,200-300,300-450,450-900] us:', np.round(tcontent(raw), 3), ' after Pi:', np.round(tcontent(new), 3))
    db = new
