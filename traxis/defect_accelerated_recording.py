"""Exact sparse readout/fused uniform execution; original recorder retained.

All scientific buffering, journaling, checkpointing, reconstruction and
visualization are inherited. The selected operator reports its active flags.
"""
import hashlib,time
from pathlib import Path
import numpy as np
from .defect_scientific_recording import ScientificExecution
from .defect_accelerated_gpu import CODE,EquivalentUniformLF2


class AcceleratedScientificExecution(ScientificExecution):
    def __init__(self,plate,partition,H,source,amplitudes,stability,*,features=None,sparse_readout=True,fused_update=True,prepared_operator=None,**kwargs):
        started=time.perf_counter()
        features=dict(compact=True,shared_mass=True,tensor=True) if features is None else dict(features)
        if features.get('mass_cache') is not None:features['mass_cache']=str(features['mass_cache'])
        self.sparse_readout=sparse_readout;self.fused_update=fused_update;self.accelerated_owned=None
        native=kwargs.get('native',True);ratio=kwargs.get('ratio',1)
        if ratio!=1:raise ValueError('Accelerated uniform profile only; retain original LTS runner')
        # The original operator can be selected independently of readout.
        if prepared_operator is not None:
            self.accelerated_owned=prepared_operator;kwargs['operator']=prepared_operator
        elif features or fused_update:
            force=plate.drive_force(amplitudes)
            self.accelerated_owned=EquivalentUniformLF2(plate,partition,force,ratio=1,native=native,budget_bytes=kwargs.get('budget_bytes'),**features)
            kwargs['operator']=self.accelerated_owned
        try:super().__init__(plate,partition,H,source,amplitudes,stability,**kwargs)
        except BaseException:
            if self.accelerated_owned is not None:self.accelerated_owned.close()
            raise
        closure=''.join(hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py')))
        identity_features={k:v for k,v in features.items() if k!='mass_cache'}  # relocation of a verified cache changes no equations
        self.fingerprint=hashlib.sha256((self.fingerprint+repr((identity_features,sparse_readout,fused_update))+closure+getattr(self.operator,'time_fingerprint','')).encode()+Path(__file__).read_bytes()+Path(__file__).with_name('defect_accelerated_gpu.py').read_bytes()).hexdigest()
        # The inherited constructor has not advanced a physical state. Replace
        # its observation identity with this full backend fingerprint.
        import json
        identity=self.directory/'accelerated-identity.json'
        if identity.exists() and json.loads(identity.read_bytes())['fingerprint']!=self.fingerprint:raise ValueError('Accelerated backend changed; preserve archive and use a new folder')
        identity.write_text(json.dumps(dict(fingerprint=self.fingerprint,features=features,sparse_readout=sparse_readout,fused_update=fused_update))+'\n')
        self.inverse_caps=self.cp.asarray(1/plate.cap);self.offset=self.probe_metadata['charge_coupling_columns'][0]
        self.finish=self.cp.RawModule(code=CODE,options=('--std=c++11','--fmad=false')).get_function('finish_record')
        if sparse_readout:del self.obs
        self.scientific_constructor_s=time.perf_counter()-started
    def _one(self):
        if not self.sparse_readout and not self.fused_update:return super()._one()
        self.take((1,),(32,),(self.data,self.counter,self.samples,np.int32(self.ratio)))
        if self.fused_update:self.operator.advance(self.old,self.u,self.H,self.samples)
        else:
            self.operator.apply(self.old,self.u,self.out,self.H,self.ratio,self.samples)
            self.cp.copyto(self.old,self.u);self.cp.copyto(self.u,self.out)
        if self.sparse_readout:
            self.observer.multiply(0,self.u,self.value)
            self.finish((1,),(32,),(self.value,self.inverse_caps,self.trace,self.counter,np.int32(self.offset),np.int32(len(self.plate.maps))))
        else:
            self.observe((1,),(256,),(self.obs,self.u,self.trace,self.counter,np.int32(self.plate.n),np.int32(len(self.plate.maps))))
            self.observer.multiply(0,self.u,self.value)
        self.store(((self.width+255)//256,),(256,),(self.value,self.record_buffer,self.counter,np.int32(self.width),np.int32(self.block)))
    def close(self):
        super().close()
        if self.accelerated_owned is not None:self.accelerated_owned.close()
