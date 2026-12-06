"""Reverify fourth-order forcing on all modes of a bounded current-geometry coupon."""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy import sparse


def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    from examples.defect_current_geometry_time_check import make_coupon
    from traxis.defect_modal_validation import ModalCoupon
    from traxis.defect_accelerated_time import FactorizedBurst,scalar_cutoff
    from traxis.defect_method_qualification import compare
    t=time.perf_counter();model=make_coupon();free=np.setdiff1d(np.arange(model.nd),model.boundary_indices()[-1]);modal=ModalCoupon(model,sparse.eye(model.nd,format='csr')[:,free]);setup=time.perf_counter()-t
    if len(modal.omega)>1800:raise MemoryError('Bounded all-mode component only')
    rows=[];refs={(f,m):modal.coefficients(f,m) for f in range(50000,300001,50000) for m in ('S0','A0')}
    for H in (350e-6/58800,350e-6/117600):
        trial=FactorizedBurst(modal,H,'fourth',stages=2);metrics=[];t=time.perf_counter()
        for (f,m),ref in refs.items():
            metric=compare(ref,trial.coefficients(f,m));metrics.append(dict(frequency_hz=f,mode=m,metrics=metric))
        upper=max(r['metrics']['upper_percent'] for r in metrics)
        if not trial.stable or upper>.1:raise ArithmeticError('Fourth-order component temporal gate failed')
        rows.append(dict(H_s=H,stable=trial.stable,metrics=metrics,worst_upper_percent=upper,verification_s=time.perf_counter()-t));print(H,upper,flush=True)
    result=dict(rows=rows,modal=modal.report,setup_s=setup,physical_PZT_diameter_m=.007,PZT_thickness_m=.0002,recording_s=.00035,all_modes_retained=True,scope='9x9-mm coupon, original discretization, not production spatial mesh temporal qualification',full_plate_transients=0,RunPod_operations=0,connected_scalar_cutoff=scalar_cutoff('fourth'))
    (a.output/'qualification.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
