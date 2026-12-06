"""Checksummed exact extrusion forms; no pickled objects or LU serialization."""
import hashlib,json,os,time,uuid
from pathlib import Path
import numpy as np
from scipy import sparse
from .defect_vectorized_forms import VectorizedExtrudedOperators
from .defect_extruded_optimization import ExtrudedRegion


def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


class CachedExtrudedOperators(VectorizedExtrudedOperators):
    def __init__(self,mesh,*,cache,quadrature=6,host_budget_bytes=None,batch=256):
        from .defect_setup_reuse import digest
        import psutil
        self.setup_cache=cache;self.host_budget_bytes=host_budget_bytes
        tick=time.perf_counter();key=hashlib.sha256((cache.namespace+digest([mesh.points_m,mesh.hexahedra,np.array([quadrature],np.int64)])).encode()).hexdigest();self.forms_key=key;folder=cache.directory/'forms';folder.mkdir(exist_ok=True);path=folder/(key+'.npz');receipt=folder/(key+'.json')
        hit=receipt.exists()
        if hit:
            info=json.loads(receipt.read_bytes())
            if not path.exists() or file_sha(path)!=info['sha256']:raise ValueError('Extruded form cache checksum')
            if path.stat().st_size>min(.3*psutil.virtual_memory().available,host_budget_bytes or float('inf')):raise MemoryError('Cached forms exceed memory headroom')
            with np.load(path,allow_pickle=False) as z:
                self.mesh=mesh;self.n=len(mesh.points_m);self.quadrature=quadrature;self.regions=[]
                for j,shapes in enumerate(info['matrix_shapes']):
                    prefix=f'r{j}';planar=[]
                    for a in range(3):
                        row=[]
                        for b in range(3):
                            p=f'{prefix}p{a}{b}';row.append(sparse.csr_matrix((z[p+'d'],z[p+'i'],z[p+'o']),shape=shapes[3*a+b]))
                        planar.append(row)
                    self.regions.append(ExtrudedRegion(z[prefix+'grid'],planar,tuple(z[prefix+f'l{k}'] for k in range(4))))
            self.volume_m3=sum(float(r.planar[2][2].sum()*r.line[0].sum()) for r in self.regions);self.report=info['report']
        else:
            super().__init__(mesh,quadrature=quadrature,host_budget_bytes=host_budget_bytes,batch=batch);data={};shapes=[]
            for j,r in enumerate(self.regions):
                prefix=f'r{j}';data[prefix+'grid']=r.grid;shapes.append([])
                for k,a in enumerate(r.line):data[prefix+f'l{k}']=a
                for a in range(3):
                    for b in range(3):
                        p=f'{prefix}p{a}{b}';m=r.planar[a][b].tocsr();data[p+'d']=m.data;data[p+'i']=m.indices;data[p+'o']=m.indptr;shapes[-1].append(m.shape)
            tmp=folder/(uuid.uuid4().hex[:16]+'.partial.npz')
            with tmp.open('wb') as f:np.savez(f,**data)
            os.replace(tmp,path);info=dict(sha256=file_sha(path),volume_m3=self.volume_m3,matrix_shapes=shapes,report=self.report)
            tmp=folder/(uuid.uuid4().hex[:16]+'.partial.json');tmp.write_text(json.dumps(info));os.replace(tmp,receipt)
        self.report=dict(self.report,forms_cache_hit=hit,preprocessing_s=time.perf_counter()-tick)
        cache.report.append(dict(label='extruded-forms',hit=hit,elapsed_s=self.report['preprocessing_s'],bytes=path.stat().st_size))

    def assemble(self,c,e,eps,density):
        """Cache material-specific CSR blocks, never factors or solver state.

        This trades explicitly reported disk space for repeated initialization
        work. The three Cartesian mass copies are not redundantly archived.
        """
        from types import SimpleNamespace
        from .defect_setup_reuse import digest
        import psutil,shutil
        tick=time.perf_counter();key=hashlib.sha256((self.forms_key+digest([c,e,eps,np.array([density])])).encode()).hexdigest();folder=self.setup_cache.directory/'assembled';folder.mkdir(exist_ok=True);path=folder/(key+'.npz');receipt=folder/(key+'.json');hit=receipt.exists()
        names=('stiffness','scalar_mass','coupling','dielectric')
        if hit:
            info=json.loads(receipt.read_bytes())
            if not path.exists() or file_sha(path)!=info['sha256']:raise ValueError('Assembled matrix cache checksum')
            if path.stat().st_size>min(.45*psutil.virtual_memory().available,self.host_budget_bytes or float('inf')):raise MemoryError('Cached assembled matrices exceed current headroom')
            result={}
            with np.load(path,allow_pickle=False) as z:
                for name in names:result[name]=sparse.csr_matrix((z[name+'d'],z[name+'i'],z[name+'o']),shape=info['shapes'][name])
            result['mass']=sparse.block_diag([result['scalar_mass']]*3,format='csr');output=SimpleNamespace(**result,volume_m3=self.volume_m3)
        else:
            output=super().assemble(c,e,eps,density);data={};shapes={}
            for name in names:
                a=getattr(output,name).tocsr();data[name+'d']=a.data;data[name+'i']=a.indices;data[name+'o']=a.indptr;shapes[name]=a.shape
            if shutil.disk_usage(folder).free<sum(a.nbytes for a in data.values())+1024**3:raise OSError('Insufficient exact setup cache disk space')
            tmp=folder/(uuid.uuid4().hex[:16]+'.partial.npz')
            with tmp.open('wb') as f:np.savez(f,**data)
            os.replace(tmp,path);tmp=folder/(uuid.uuid4().hex[:16]+'.partial.json');tmp.write_text(json.dumps(dict(sha256=file_sha(path),shapes=shapes)));os.replace(tmp,receipt)
        self.setup_cache.report.append(dict(label='assembled-matrices',hit=hit,elapsed_s=time.perf_counter()-tick,bytes=path.stat().st_size))
        return output
