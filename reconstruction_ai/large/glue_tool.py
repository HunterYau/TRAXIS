"""Runs inside a copy of branch research/glue-table (ready.py makes one) and lets the original tool calculate signals, so that glue.py can be compared with it. Not used for training.

  python glue_tool.py HEALTHY OUT PLATE PARTS [PLATE PARTS ...]"""
import os
import sys

sys.path.insert(0, os.getcwd())
import numpy as np

KHZ = (100, 150, 200, 250, 300)


def main(healthy, out, *files):
    from examples import dsm_glue_tool as t, dsm_response as rs
    G = t.Glue(healthy, 'dataset510/glue/split_30um.npz', 'dataset510/glue/table.npz'); q = [int(np.flatnonzero(np.isclose(G.h['burst_hz'], k*1e3))[0]) for k in KHZ]; times = np.arange(2100)*2e-7; U = np.vstack([np.random.default_rng(5).uniform(10, 60, (2, 8)), np.full(8, 10.), np.full(8, 60.)]); r = {}
    for i, (plate, parts) in enumerate(zip(files[::2], files[1::2])):
        for j, u in enumerate(U):
            a = G.adjust(plate, parts, dict(zip(t.ALL, map(float, u)))); r[f'{i}_{j}_healthy'], r[f'{i}_{j}_defect'] = (rs.rebuild(a[k], G.h['burst_filter'][q], G.h['frequency_hz'], times, G.h['scale']) for k in ('response_healthy', 'response'))
    np.savez(out, um=U, **r)


if __name__ == '__main__': main(*sys.argv[1:])
