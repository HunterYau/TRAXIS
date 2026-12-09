import unittest,tempfile,json,importlib.util
from pathlib import Path
import numpy as np
from scipy.signal import fftconvolve


@unittest.skipUnless(importlib.util.find_spec('h5py'),'HDF5 dependency required')
class ModalRecordingPostTests(unittest.TestCase):
    def test_extra_stress_columns_do_not_become_fake_electrical_ports(self):
        import h5py
        from traxis.defect_scientific_recording import JournalH5
        from traxis.defect_scientific_post import reconstruct_probes
        root=Path('outputs/modal-arrival');root.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as d:
            directory=Path(d);science=directory/'phase-0/science';science.mkdir(parents=True);count=65;width=7;H=1e-7
            meta=dict(H_s=H,host_node_ids=[0],coordinates_m=[[0.,0.,.003175]],displacement_columns=[0,3],charge_coupling_columns=[3,5],
                modal_histories=dict(additional_column_range=[5,7],descriptors=[dict(quantity='stress',units='Pa'),dict(quantity='displacement',units='m')]))
            (science/'probe-metadata.json').write_text(json.dumps(meta))
            kernels=np.sin(np.arange(count)[:,None]*.2)*np.arange(1,width+1)[None,:];writer=JournalH5(science/'linear-kernels.h5',width)
            writer.put(1,kernels[1:]);writer.close();source=np.sin(np.arange(count)*.1);source[0]=0.
            output=reconstruct_probes(directory,{50000:source},1,np.array([1.,0.]),np.array([2.,3.]),[0],H)
            expected=fftconvolve(kernels,source[1:,None],axes=0)[:count]
            with h5py.File(output,'r') as f:
                np.testing.assert_allclose(f['50000/displacement_m'][:,0,:],expected[:,:3],atol=1e-12)
                np.testing.assert_allclose(f['50000/additional_linear_observables'][:],expected[:,5:],atol=1e-12)
                np.testing.assert_allclose(f['50000/electrode_charge_c'][:,0],2*source-expected[:,3],atol=1e-12)
                np.testing.assert_array_equal(f['50000/electrode_charge_c'][:,1],0.)

if __name__=='__main__':unittest.main()
