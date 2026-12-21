import sys, numpy as np
from examples import dsm_assemble as da, dsm_assemble_walls as aw, dsm_stage5_free as sf
from examples.dataset_step2_axisym import band_weight_v4
da.MAP_V2 = dict(ramp=25e-6, end=sf.WIN); sf.T_SPLIT = 150e-6
R = sf.runs(); run = R['T']; T, _ = da.load_table(); dt = run['dt']
inc = da.fit_position(run, 'B', sf.CENTRE['B'], t_split=sf.T_SPLIT)
W4 = band_weight_v4(aw.BINS)[:, None, None, None]; Pi = aw.Trunc(300e-6)
Ms0 = aw.wall_matrices('free', 'B', 'B')
def run_it(label, Ms, mode):
    db = Pi(da.scatter(T, (W4*inc['coef'].sum(1))[:, None])[:, 0]); out = []
    for it in range(12):
        a = aw.apply_op(Ms, db)
        new = Pi(da.scatter(T, (Pi(a) if mode == 'PiA' else a)[:, None])[:, 0])
        out.append(np.linalg.norm(new)/np.linalg.norm(db) if it == 0 else np.linalg.norm(new)/max(n0, 1e-300)); n0 = np.linalg.norm(new); db = new
    print(f'{label:40s} {mode}: |db_k| growth', ' '.join(f'{x:.2g}' for x in out))
for lo in (0, 13, 20):
    Ms = [M if b >= lo else np.zeros_like(M) for b, M in enumerate(Ms0)]
    for mode in ('PiA', 'noPiA'):
        run_it(f'M zeroed below bin {lo} ({aw.BINS[lo]/1e3:.0f} kHz)', Ms, mode)
# S0/SH0 outgoing columns zeroed (A0 only) everywhere
Ms = [M.copy() for M in Ms0]
for M in Ms: M[..., [0, 2]] = 0
run_it('A0 initial type only (all bins)', Ms, 'PiA')
