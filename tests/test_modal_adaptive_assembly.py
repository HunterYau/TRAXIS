import unittest
from examples.modal_adaptive_reprocess import plateau
from examples.modal_adaptive_assemble import classify,path_status_of


def task(mesh,n,s0,a0):
    m=lambda v:dict(E1_envelope_peak_s=v,status='identified_packet' if v is not None else 'unresolved')
    return dict(mesh=mesh,margin_n=n,status='complete',modes=dict(S0=m(s0),A0=m(a0)))


class PlateauTests(unittest.TestCase):
    def test_selects_smallest_stable_multiple_common_to_both_meshes(self):
        fc=200000.;tol=.05/fc
        A=[task('fine',0,10e-6,20e-6),task('fine',1,10.1e-6,20.0e-6),task('fine',2,10.1e-6,20.0e-6),task('fine',3,10.1e-6,20.0e-6),task('fine',4,10.1e-6,20.0e-6)]
        A+=[task('coarse',n,10e-6+(1e-6 if n<2 else 0),20e-6) for n in range(5)]
        n,_,status=plateau(A,fc,tol);self.assertEqual((n,status),(2,'converged'))

    def test_unidentified_everywhere_defaults_and_flags(self):
        A=[task(m,n,None,None) for m in ('fine','coarse') for n in range(5)]
        n,_,status=plateau(A,1e5,.05/1e5);self.assertEqual((n,status),(2,'not_converged_default_2L'))


class ReliabilityTests(unittest.TestCase):
    def base(self,**kw):
        r=dict(identified=True,arrival_s=20e-6,period_s=5e-6,uncertainty_halfwidth_s=.2e-6,estimator_spread_s=.3e-6,lost_in_variants=[],
            estimators_s=dict(E1_envelope_peak_s=20e-6,E2_group_delay_peak_s=19e-6,E3_track_s=20.2e-6,E4_point_peak_s=20.1e-6));r.update(kw);return r

    def test_classes(self):
        self.assertEqual(classify(self.base(),'direct'),'qualified')
        self.assertEqual(classify(self.base(),'direct_overlap_risk'),'conditional')  # overlap risk never qualifies
        self.assertEqual(classify(self.base(uncertainty_halfwidth_s=1e-6),'direct'),'conditional')
        self.assertEqual(classify(self.base(lost_in_variants=['common_window']),'direct'),'tentative')
        self.assertEqual(classify(self.base(estimators_s=dict(E1_envelope_peak_s=20e-6,E3_track_s=24e-6)),'direct'),'conditional')
        self.assertEqual(classify(self.base(identified=False),'direct'),'unresolved')
        self.assertEqual(classify(self.base(),'overlapping_paths'),'tentative')
        self.assertEqual(classify(self.base(group_velocity=dict(group_velocity_m_s=8000.,physically_consistent=False)),'direct'),'tentative')

    def test_path_status(self):
        p=lambda att,kind,label:[dict(attribution=att,candidates=[dict(kind=kind,label=label)])]
        self.assertEqual(path_status_of(p('attributed','direct','A0 direct from actuator'),'A0'),'direct')
        self.assertEqual(path_status_of(p('attributed','direct','A0->A0(floor)->A0'),'A0'),'transmitted')
        self.assertEqual(path_status_of(p('attributed','converted','S0->A0(floor)->A0'),'A0'),'converted')
        # Floor-mode variants of the same in/out mode are ONE transmitted arrival...
        floor=[dict(attribution='overlapping_paths',candidates=[dict(kind='direct',label='A0->A0(floor)->A0'),dict(kind='converted',label='A0->S0(floor)->A0')])]
        self.assertEqual(path_status_of(floor,'A0'),'transmitted')
        risk=[dict(attribution='attributed_overlap_risk',overlap_risk_labels=['A0->S0(floor)->A0'],candidates=[dict(kind='direct',label='A0->A0(floor)->A0')])]
        self.assertEqual(path_status_of(risk,'A0'),'transmitted')
        # ...but an S0<->A0 conversion inside the packet blocks attribution.
        mixed=[dict(attribution='overlapping_paths',candidates=[dict(kind='direct',label='A0->A0(floor)->A0'),dict(kind='converted',label='S0->S0(floor)->A0')])]
        self.assertEqual(path_status_of(mixed,'A0'),'overlapping_paths')
        conv=[dict(attribution='attributed_overlap_risk',overlap_risk_labels=['S0->A0(floor)->A0'],candidates=[dict(kind='direct',label='A0->A0(floor)->A0')])]
        self.assertEqual(path_status_of(conv,'A0'),'transmitted_overlap_risk')


if __name__=='__main__':unittest.main()
