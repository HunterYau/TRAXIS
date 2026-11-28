"""Paired GPU event timings with shared operands and alternating order."""
import time
import numpy as np


def paired_actions(cp,actions,*,factors=(),repetitions=8,samples=9):
    stream=cp.cuda.Stream(non_blocking=True)
    for factor in factors:factor.bind_stream(stream)
    graphs={};rng=np.random.default_rng(967)
    with stream:
        for name,action in actions.items():
            action();stream.synchronize();stream.begin_capture()
            try:
                for _ in range(repetitions):action()
            finally:graphs[name]=stream.end_capture()
        deadline=time.perf_counter()+.25
        while time.perf_counter()<deadline:
            for name in rng.permutation(list(graphs)):graphs[name].launch(stream=stream)
            stream.synchronize()
        measurements={name:[] for name in actions};orders=[]
        for _ in range(samples):
            order=list(rng.permutation(list(graphs)));orders.append(order)
            for name in order:
                a=cp.cuda.Event();b=cp.cuda.Event();a.record(stream)
                for _ in range(3):graphs[name].launch(stream=stream)
                b.record(stream);b.synchronize();measurements[name].append(cp.cuda.get_elapsed_time(a,b)/(3*repetitions))
    for factor in factors:factor.bind_stream()
    return dict(results={name:dict(median_ms=float(np.median(values)),samples_ms=values) for name,values in measurements.items()},
        random_order_seed=967,orders=orders,warmup_wall_seconds=.25,actions_per_graph=repetitions,
        qualification='Same live factors/inputs, precompiled captured graphs, randomized alternating order; local component only')
