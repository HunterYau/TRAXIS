"""Bounded actual-size PZT coupon / native element qualification, not a plate.

Quarter symmetry extracts the voltage-producing x-even, y-even field. Exterior
Lamb displacements drive a FINITE REFLECTING coupon, not an outgoing-wave or
isolated-scattering reference. No time evolution or production setting changes.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from traxis.config import Material
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.pzt_contact_coupon_research import base_patches,mesh_from_patches
from traxis.defect_high_order_reference import HighOrderComponentPlate,elevate_q2
from traxis.defect_component_transfer_research import SparsePortDefectComponent


class CouponView(SparsePortDefectComponent):
    """Reuse existing harmonic equations and source, generalize ONLY boundary size."""
    def __init__(self,plate):
        self.host=plate.host_mesh;self.body=plate.body_mesh;self.host_material=plate.host_material
        self.nh=len(self.host.points_m);self.nd=plate.n;self.hmap=plate.hmap;self.t=plate.maps[0];self.components=plate.components
        internal=np.flatnonzero(self.body.points_m[:,2]>1e-14)
        self.xyz=np.vstack([np.tile(self.host.points_m,(3,1)),np.tile(self.body.points_m[internal],(3,1))])
        for key in ('k','m','bi','di','psi','inside'):setattr(self,key,getattr(plate,key))
        self.g=plate.g.toarray()[:,0];self.cap=plate.cap[0]
        median=float(np.median(self.k.diagonal()[self.k.diagonal()>0]));self.scale_v=np.sqrt(median/self.cap);self.scale_i=np.sqrt(median/np.median(self.di.diagonal()))

    def boundary_indices(self,parity='even'):
        if parity!='even':raise ValueError('Declared voltage-producing quarter symmetry only')
        width=float(self.host.points_m[:,:2].max());edge=np.flatnonzero(np.any(abs(self.host.points_m[:,:2]-width)<1e-12,axis=1))
        physical=np.concatenate([edge+c*self.nh for c in range(3)]);mapping=self.hmap[physical].tocsr()
        if np.any(np.diff(mapping.indptr)!=1):raise ArithmeticError('Boundary is not independent')
        exterior=mapping.indices;mask=np.zeros(self.nd,bool)
        for axis in (0,1):mask|=(self.components==axis)&(abs(self.xyz[:,axis])<1e-13)
        extra=np.setdiff1d(np.flatnonzero(mask),exterior)
        return edge,exterior,extra,np.r_[exterior,extra]


def native_element_mesh(mesh,element):
    """One actual curved sector with the original Q2 geometry controls."""
    from types import SimpleNamespace
    ids=mesh.hexahedra[element];xyz=mesh.points_m[ids];n=mesh.order+1;local=np.arange(len(ids)).reshape(n,n,n)
    corners=local[(0,-1,-1,0,0,-1,-1,0),(0,0,-1,-1,0,0,-1,-1),(0,0,0,0,-1,-1,-1,-1)]
    return SimpleNamespace(order=mesh.order,geometry_order=mesh.order,points_m=xyz,element_nodes=np.arange(len(ids))[None],
        hexahedra=np.arange(len(ids))[None],geometry_points_m=xyz,geometry_elements=np.arange(len(ids))[None],corner_points_m=xyz[corners],corner_elements=np.arange(8)[None])


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--native',action='store_true');parser.add_argument('--halfwidth-mm',type=float,default=17.5);parser.add_argument('--orders',nargs='+',type=int,default=[2,4,5]);parser.add_argument('--subdivisions',type=int,default=1);parser.add_argument('--quadrature-offset',type=int,default=3);a=parser.parse_args()
    if a.output.exists():raise FileExistsError('Use a fresh component result folder')
    a.output.mkdir(parents=True);root=Path(__file__).resolve().parents[1];pm=PiezoMaterial.from_profile(read_profile(root/'configs/pzt/nce51-noliac-ver1404.json'))
    if not 4<=a.halfwidth_mm<=20 or any(p not in (2,3,4,5) for p in a.orders) or a.subdivisions not in (1,2) or a.quadrature_offset not in (1,3,5):raise ValueError('Bounded actual-size coupon only')
    width=a.halfwidth_mm/1000;scale=.0035/.0008;patches,count,_=base_patches(pm,width/scale);patches*=scale
    results=dict(scope=__doc__,physical_pzt_radius_m=.0035,pzt_thickness_m=.0002,host_thickness_m=.003175,
        host_halfwidth_m=width,subdivisions=a.subdivisions,configurations=[],full_plate_steps=0,RunPod_operations=0)
    for order in a.orders:
        start=time.perf_counter();kwargs=dict(order=order,half_y=True,quarter_voltage=True)
        host=mesh_from_patches(patches,a.subdivisions,[0.,.0015,.003175],**kwargs);body=mesh_from_patches(patches[:count],a.subdivisions,[0.,.0002],**kwargs)
        plate=HighOrderComponentPlate(host,body,Material(),pm,[dict(center_xy_m=[0.,0.],surface='top')],quadrature=order+a.quadrature_offset,max_dofs=24000);view=CouponView(plate)
        row=dict(order=order,quadrature=order+a.quadrature_offset,mechanical_dofs=plate.n,interior_electrical_dofs=len(plate.inside),initialization_s=time.perf_counter()-start,
            quarter_capacitance_f=plate.cap[0],contact=plate.report['contact_checks'],responses=[])
        for f in (50000,100000,150000,200000,250000,300000):
            tick=time.perf_counter();sol=view.solve(f)
            for mode,r in sol.items():row['responses'].append(dict(frequency_hz=f,mode=mode,voltage_v=[r['voltage_v'].real,r['voltage_v'].imag],
                residual=r['residual'],port_charge_c=[r['port_charge_c'].real,r['port_charge_c'].imag],solve_both_modes_s=time.perf_counter()-tick,
                estimated_factor_bytes=r['factor_storage_estimate_bytes']))
            print('ACTUAL-SIZE COUPON',order,f,'S0/A0 complete',flush=True)
        if a.native and order in (4,5):
            from examples.defect_native_reference import compare
            # Last cell is a curved annular PZT sector, not a fictitious box.
            row['native_elastic_reference']=compare(native_element_mesh(body,len(body.hexahedra)-1),Material(),order+3)
        results['configurations'].append(row)
        results['comparisons']=[]
        ref=results['configurations'][-1]
        for other in results['configurations'][:-1]:
            for c,r in zip(other['responses'],ref['responses']):
                cv=complex(*c['voltage_v']);rv=complex(*r['voltage_v']);results['comparisons'].append(dict(candidate_order=other['order'],reference_order=ref['order'],
                    frequency_hz=r['frequency_hz'],mode=r['mode'],relative_voltage_difference_percent=100*abs(cv-rv)/max(abs(rv),1e-300),
                    absolute_voltage_difference_v=abs(cv-rv),phase_difference_deg=float(np.angle(cv/rv,deg=True)),amplitude_ratio=abs(cv)/max(abs(rv),1e-300)))
        (a.output/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
        plate.close();del plate,view
    print('COUPON COMPLETE. No propagating/full-plate validation claimed.',flush=True)

if __name__=='__main__':main()
