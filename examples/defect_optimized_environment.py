"""Manual destination ABI/graph checks: tiny matrices, zero plate steps."""
def main():
    from examples.defect_h100_environment import main as original
    original()  # Retains original Python/hardware/allocation/SpSM checks.
    import numpy as np,cupy as cp,json
    from traxis.defect_native_dgemm import NativeDgemm
    A=cp.asarray(np.array([[2.,.2],[.2,3.]]),order='F');b=cp.ones((2,3),order='F',dtype=cp.float64);out=cp.empty_like(b);plan=NativeDgemm(A,b,out);s=cp.cuda.Stream(non_blocking=True);plan.bind_stream(s)
    with s:
        plan.solve();s.synchronize();s.begin_capture();plan.solve();graph=s.end_capture();b[:]=2.;graph.launch(stream=s);s.synchronize();answer=cp.asnumpy(out)
    expected=np.array([[2.,.2],[.2,3.]])@np.full((2,3),2.);error=float(np.linalg.norm(answer-expected)/np.linalg.norm(expected));identity=plan.identity;plan.close()
    if error>2e-12:raise ArithmeticError('Native Dgemm changed-input graph failed')
    print(json.dumps(dict(new_native_dgemm=identity,relative_error=error,plate_steps=0),indent=2))

if __name__=='__main__':main()
