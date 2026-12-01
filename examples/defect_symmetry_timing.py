"""One paired 50-kHz timing on a bounded frozen coupon, not a plate run."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time
from pathlib import Path
import psutil
from traxis.defect_component_optimized import StructuredDefectComponent
from traxis.defect_workload_research import RestrictedHarmonic
from traxis.defect_observable_symmetry import DiagonalVoltageSubspace
from traxis.pzt_contact_coupon_research import base_patches
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.config import Material
from examples.defect_resolution_transfer import configurations,meshes,FLOOR
from examples.defect_physics_audit import ROOT
from examples.defect_optimization_check import save


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--geometry',choices=['intact','recessed'],required=True);args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project component output required')
    out.mkdir(parents=True,exist_ok=True)
    if psutil.virtual_memory().available<4*2**30:raise MemoryError('Need 4 GiB paired component headroom')
    pm=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'));patches,count,_=base_patches(pm)
    h,b=meshes(configurations()['defect-floor2p5um-deep16-angular4'],patches,count,FLOOR if args.geometry=='recessed' else 0.)
    model=StructuredDefectComponent(h,b,Material(),pm);space=DiagonalVoltageSubspace(model);reduced=RestrictedHarmonic(model,space)
    tick=time.perf_counter();a=model.solve(50000);before=time.perf_counter()-tick
    tick=time.perf_counter();b=reduced.solve(50000);after=time.perf_counter()-tick
    error=max(100*abs(a[m]['voltage_v']-b[m]['voltage_v'])/abs(a[m]['voltage_v']) for m in ('S0','A0'))
    if error>1e-5:raise ArithmeticError('Symmetry paired voltage mismatch')
    save(out/'paired.json',dict(geometry=args.geometry,frequency_hz=50000,reference_commit='da2a85c',baseline_s=before,reduced_s=after,
        speedup=before/after,relative_voltage_error_percent=error,subspace=reduced.report,
        peak_rss_bytes=getattr(psutil.Process().memory_info(),'peak_wset',psutil.Process().memory_info().rss),
        scope='Single same-process paired timing; not GPU throughput or a full-plate runtime',full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))
    print('paired symmetry',args.geometry,before,after,'speedup',before/after,flush=True)


if __name__=='__main__':main()
