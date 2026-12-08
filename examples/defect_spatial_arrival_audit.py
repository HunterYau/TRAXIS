"""Reprocess immutable saved voltages; compare default and independent timing."""
import argparse,json
from pathlib import Path
import numpy as np
from examples.recalculate_defect_arrivals import calculate
from traxis.arrival import adaptive_packet
from traxis.config import Material


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    reference=calculate(a.run,a.output);cfg=json.loads((a.run/'prepared.json').read_bytes())['config'];g=cfg['geometry']
    tx=np.array(next(p for p in cfg['ports'] if p['driven'])['center_xy_m']);checks=[]
    images=[[-tx[0],tx[1]],[2*g['dimensions_m'][0]-tx[0],tx[1]],[tx[0],-tx[1]],[tx[0],2*g['dimensions_m'][1]-tx[1]]]
    for row in reference['rows']:
        index=next(i for i,p in enumerate(cfg['ports']) if p['id']==row['receiver']);rx=np.array(cfg['ports'][index]['center_xy_m'])
        for mesh in ('coarse','fine'):
            with np.load(a.run/'runs'/mesh/f"{row['frequency_hz']//1000}khz/waveforms.npz",allow_pickle=False) as z:
                pick=adaptive_packet(z['time_s'],z['voltage_v'][:,index],row['frequency_hz'],row['mode'],distance_m=float(np.linalg.norm(tx-rx)),thickness_m=g['thickness_m'],material=Material(**cfg['host_material']),cycles=5,reflection_distance_m=min(float(np.linalg.norm(rx-v)) for v in images))
            old=row[mesh];peak=abs(pick['packet_peak_us']-old['packet_peak_us']);gate=float(np.max(abs(np.array(pick['search_gate_us'])-old['search_gate_us'])))
            if peak>1e-10 or gate>1e-6 or pick['status']!=old['status']:raise ArithmeticError('Default analytical extension disagrees with independent root/profile reference')
            checks.append(dict(frequency_hz=row['frequency_hz'],mode=row['mode'],mesh=mesh,peak_difference_us=peak,search_gate_difference_us=gate,status=pick['status']))
    (a.output/'default-arrival-verification.json').write_text(json.dumps(dict(checks=checks,new_simulations=0,production_timing_helper_used_without_patch=True,original_waveforms_unchanged=True),indent=2)+'\n')

if __name__=='__main__':main()
