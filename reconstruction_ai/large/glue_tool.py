"""Runs inside a copy of branch research/glue-table (ready.py makes one) and lets the original tools calculate signals, so that glue.py and positions.py can be compared with them. Not used for training.

  python glue_tool.py signals HEALTHY OUT PLATE PARTS [PLATE PARTS ...]     signals with random glue and position errors
  python glue_tool.py table OUT                                             glue_tables/move.npz: the wave table of the position tool, with its wave numbers and receiving strengths, and the healthy responses of its example"""
import os
import sys

sys.path.insert(0, os.getcwd())
import numpy as np

KHZ = (100, 150, 200, 250, 300); DRAWS = 6


def signals(healthy, out, *files):
    """DRAWS random draws as the tool makes them (0.1 mm, 10-60 um), then all 10 um and all 60 um with moves of 0.2 mm in x and y."""
    from examples import dsm_response as rs
    from examples.dsm_glue_tool import Glue
    from examples.dsm_move_tool import ALL, HealthyTool
    T, G = HealthyTool(healthy), Glue(healthy, 'dataset510/glue/split_30um.npz', 'dataset510/glue/table.npz'); q = [int(np.flatnonzero(np.isclose(G.h['burst_hz'], k*1e3))[0]) for k in KHZ]; times = np.arange(2100)*2e-7; rng = np.random.default_rng(5); E = [T.draw(rng) for _ in range(DRAWS)]
    for um in (10., 60.): E.append(dict(moves_mm={p: tuple(rng.choice([-.2, .2], 2)) for p in ALL}, um=dict.fromkeys(ALL, um)))
    r = {}
    for i, (plate, parts) in enumerate(zip(files[::2], files[1::2])):
        for j, e in enumerate(E): a = T.damaged(G, plate, parts, **e); r[f'{i}_{j}_healthy'], r[f'{i}_{j}_defect'] = (rs.rebuild(a[k], G.h['burst_filter'][q], G.h['frequency_hz'], times, G.h['scale']) for k in ('response_healthy', 'response'))
    np.savez(out, um=[[e['um'][p] for p in ALL] for e in E], mm=[[e['moves_mm'][p] for p in ALL] for e in E], **r)


def table(out):
    from examples import dsm_move_table as mt, dsm_move_tool as tool
    M = mt.Move(tool.SMALL); z = np.load(tool.EXAMPLE); np.savez(out, S0=M.S.astype(np.complex64), A0=M.A.astype(np.complex64), wavenumber=mt.K, receive=M.C, frequency_hz=mt.F, **{k: z[k] for k in ('response', 'burst_filter', 'burst_hz', 'scale')}, **{k: np.load(tool.SMALL)[k] for k in ('transmitter', 'receiver')})


if __name__ == '__main__': dict(signals=signals, table=table)[sys.argv[1]](*sys.argv[2:])
