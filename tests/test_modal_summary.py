import copy,unittest
from examples.summarize_modal_arrivals import mechanical_rows


class SummaryTests(unittest.TestCase):
    def test_rejected_diagnostic_peak_is_never_reported_as_an_accepted_arrival(self):
        modes=[dict(mode=m,packet=dict(time_s=42e-6,packet_clipped=True),status='unresolved',qualified_spectral_energy_fraction=.3,
                    source_relative_group_delay=dict(status='composite_phase_slope',delay_s=17e-6),local_velocity={}) for m in ('S0','A0')]
        report=dict(rows=[dict(mesh='fine',frequency_hz=150000,region='downstream',reference_x_m=.3,
                              products=[dict(model='plane',end_s=80e-6,modes=modes,bins=[])])]);original=copy.deepcopy(report)
        summary,variants,bins=mechanical_rows(report)
        self.assertTrue(all(v['packet_peak_us'] is None and v['group_delay_median_us'] is None for v in summary))
        self.assertTrue(all(v['reliability']=='unresolved' for v in summary))
        self.assertEqual(variants[0]['diagnostic_peak_us'],42.);self.assertEqual(report,original)


if __name__=='__main__':unittest.main()
