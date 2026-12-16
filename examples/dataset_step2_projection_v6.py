"""Amendment 6: projection of the trimmed queue (writes docs/research-results/dataset-step2/fd_pilot_v6.json).

python -m examples.dataset_step2_projection_v6

Basis: fd_pilot_v5.json per task, and the measured check (b) incident A0 task (9.3 min, healthy orders of the unrefined round
model). checkb_compare_v6 (A0): the defect orders plus a few extra healthy ones ~ 1.3 x the A0 incident task.
Trimmed Diligent: experiment = 3 of the 9 shapes (the nominal depths) of the v5 diligent_exp estimate; FE 72 mm = its
D^2 share of the v5 diligent_fe estimate (nnz and N both grow with D). Wandowski: as v5 (measured pilots).
"""
import json

from examples.dataset_step2_axisym import DOCS, jdump

FE_D = (30, 36, 50, 57, 60, 66, 72)


def main():
    from examples.dataset_step2_queue import tasks
    v5 = json.loads((DOCS/'fd_pilot_v5.json').read_text()); p5 = v5['projection']
    a0 = 9.3*60
    proj = dict(checkb_incident_A0=p5['checkb_incident_A0'], checkb_incident_A1=p5['checkb_incident_A1'], checkb_incident_A2=p5['checkb_incident_A2'],
                checkb_decide_v6=30., checkb_compare_v6=1.3*a0,
                diligent_exp_50pct=p5['diligent_exp']*3/9, diligent_fe_D72=p5['diligent_fe']*72**2/sum(D**2 for D in FE_D),
                diligent_analyse_trimmed=60., wandowski_LF=p5['wandowski_LF'], wandowski_HF=p5['wandowski_HF'], wandowski_analyse=60., STOP_before_tables=0.)
    proj = {n: proj[n] for n, _ in tasks(1)}
    jdump(DOCS/'fd_pilot_v6.json', dict(projection=proj, basis=__doc__.strip(), measured_done=dict(checkb_incident_A0_min=9.3, checkb_incident_A1_min=11.1,
                                                                                                    checkb_incident_A2_min=23.9)))
    for n, v in proj.items(): print(f'{n:28s} {v/3600:.2f} h')
    rem = {k: v for k, v in proj.items() if not k.startswith('checkb_incident')}
    print(f'remaining {sum(rem.values())/3600:.2f} h')


if __name__ == '__main__':
    main()
