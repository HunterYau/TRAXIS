"""Opt-in exact preprocessing reuse. No time integration or GPU changes.

Caches contain only non-pickled numeric arrays. Cache identity includes source
closure and complete numeric inputs. Corruption fails closed; it is never a
reason to skip physical or stability validation.
"""
import hashlib,json,os,time,uuid
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from .defect_complete_layout import CompleteDefectivePlate


def digest(values):
    h=hashlib.sha256()
    for value in values:
        if sparse.issparse(value):
            a=value.tocsr(copy=True);a.sum_duplicates();a.sort_indices()
            h.update(b'CSR');h.update(str(a.shape).encode())
            for v in (a.indptr,a.indices,a.data):h.update(digest([v]).encode())
        else:
            a=np.ascontiguousarray(value)
            if a.dtype.hasobject:raise TypeError('Object data are not cacheable')
            h.update(a.dtype.str.encode());h.update(str(a.shape).encode());h.update(memoryview(a).cast('B'))
    return h.hexdigest()


def code_key():
    root=Path(__file__).resolve().parent
    return hashlib.sha256(b''.join(p.name.encode()+p.read_bytes() for p in sorted(root.glob('*.py')))).hexdigest()


class ArrayCache:
    def __init__(self,directory):
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True)
        self.namespace=code_key();self.report=[]

    def array(self,label,inputs,compute):
        tick=time.perf_counter();key=hashlib.sha256((self.namespace+label+digest(inputs)).encode()).hexdigest()
        path=self.directory/(key+'.npy');receipt=self.directory/(key+'.json')
        hit=receipt.exists()
        if hit:
            info=json.loads(receipt.read_bytes())
            if info['key']!=key or not path.exists():raise ValueError('Incomplete setup cache')
            value=np.load(path,allow_pickle=False)
            if digest([value])!=info['sha256']:raise ValueError('Setup cache checksum failed')
        else:
            value=np.asarray(compute())
            if value.dtype!=np.float64 or not np.isfinite(value).all():raise ValueError('Only finite FP64 setup arrays')
            token=uuid.uuid4().hex;tmp=path.with_name(token[:16]+'.partial.npy')
            with tmp.open('wb') as f:np.save(f,value,allow_pickle=False)
            os.replace(tmp,path)
            temp=receipt.with_name(token[:16]+'.partial.json')
            temp.write_text(json.dumps(dict(key=key,sha256=digest([value]),shape=value.shape,dtype=str(value.dtype))))
            os.replace(temp,receipt)
        self.report.append(dict(label=label,hit=hit,bytes=value.nbytes,elapsed_s=time.perf_counter()-tick))
        return value


class SharedMassFactory:
    """Reuse only byte-identical scalar regional problems, before LU work."""
    def __init__(self):self.values={};self.report=[]
    def __call__(self,inputs,n):
        from .defect_extruded_optimization import ConsistentRegionMass
        from .defect_mass_leaf_research import LeafCondensedMass
        tick=time.perf_counter();values=[np.array([n,len(inputs)],dtype=np.int64)]
        for op,rho,mapping in inputs:
            values.extend((np.array([rho]),mapping,np.array([op.n,len(op.regions)],dtype=np.int64)))
            for r in op.regions:values.extend((r.grid,*r.line,r.planar[2][2]))
        key=digest(values);hit=key in self.values
        if not hit:self.values[key]=LeafCondensedMass(ConsistentRegionMass(inputs,n))
        self.report.append(dict(hit=hit,elapsed_s=time.perf_counter()-tick,n=n))
        return self.values[key]


class ReusedInitializationPlate(CompleteDefectivePlate):
    def __init__(self,*args,**kwargs):
        from functools import partial
        from .defect_cached_forms import CachedExtrudedOperators
        self.setup_cache=kwargs.pop('setup_cache')
        super().__init__(*args,operator_factory=partial(CachedExtrudedOperators,cache=self.setup_cache),**kwargs)

    def _initialize(self,*args,**kwargs):
        factory=SharedMassFactory()
        super()._initialize(*args,mass_factory=factory,group_factory=shared_group,**kwargs)
        self.report['exact_initial_mass_reuse']=factory.report
        self.report['shared_cpu_mass_group']=isinstance(self.grouped_mass,SharedGroupedMass)


class SharedGroupedMass:
    """Exact multiple-RHS action without triplicating sparse CPU factors.

    Legacy factor/reference attributes are constructed lazily if an older
    device adapter needs them. The regional adapter does not access them.
    """
    def __init__(self,inverses,columns,n):
        self.inverses=inverses;self.columns=columns;self.n=n;self.fallback=None
    def solve(self,rhs):
        b=np.asarray(rhs);one=b.ndim==1
        if one:b=b[:,None]
        if b.ndim!=2 or b.shape[0]!=self.n:raise ValueError('Incorrect Cartesian mass RHS')
        packed=np.concatenate([b[c] for c in self.columns],axis=1);solved=self.inverses[0].solve(packed);out=np.empty_like(b,dtype=np.result_type(b.dtype,float));width=b.shape[1]
        for j,c in enumerate(self.columns):out[c]=solved[:,j*width:(j+1)*width]
        return out[:,0] if one else out
    def __getattr__(self,name):
        if name.startswith('_'):raise AttributeError(name)
        from .grouped_component_mass_research import group_leaf_inverses
        if self.fallback is None:self.fallback=group_leaf_inverses(self.inverses,self.columns,self.n)
        return getattr(self.fallback,name)


def shared_group(inverses,columns,n):
    from .grouped_component_mass_research import group_leaf_inverses
    if len(inverses)==3 and all(a is inverses[0] for a in inverses) and all(len(c)==len(columns[0]) for c in columns) and np.array_equal(np.sort(np.concatenate(columns)),np.arange(n)):
        return SharedGroupedMass(inverses,columns,n)
    return group_leaf_inverses(inverses,columns,n)


def cached_mesh(config,resolution,cache):
    from .defect_launch_geometry import make_mesh
    root=Path(__file__).resolve().parents[1]
    identity=json.dumps(dict(geometry=config['geometry'],ports=config['ports'],resolution=resolution),sort_keys=True).encode()
    profile=(root/config['material_profile']).read_bytes();key=np.frombuffer(identity+profile,dtype=np.uint8)
    # Packing coordinates/connectivity into ONE FP64 array would lose integer
    # representation. Keep independent typed arrays with a transaction receipt.
    folder=cache.directory/'meshes';folder.mkdir(exist_ok=True)
    name=hashlib.sha256((cache.namespace+digest([key])).encode()).hexdigest();path=folder/(name+'.npz');receipt=folder/(name+'.json');tick=time.perf_counter()
    if receipt.exists():
        info=json.loads(receipt.read_bytes())
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=info['sha256']:raise ValueError('Mesh cache corrupted')
        with np.load(path,allow_pickle=False) as z:data={k:z[k] for k in z.files}
        meshes=[]
        for prefix in ('h','b'):
            xyz=data[prefix+'p'];cells=data[prefix+'c']
            meshes.append(SimpleNamespace(points_m=xyz,hexahedra=cells,element_nodes=cells,geometry_points_m=xyz,geometry_elements=cells,order=2,geometry_order=2))
        hit=True
    else:
        meshes=make_mesh(config,resolution);tmp=folder/(uuid.uuid4().hex[:16]+'.partial.npz')
        with tmp.open('wb') as f:np.savez(f,hp=meshes[0].points_m,hc=meshes[0].hexahedra,bp=meshes[1].points_m,bc=meshes[1].hexahedra)
        os.replace(tmp,path);tmp=receipt.with_name(uuid.uuid4().hex[:16]+'.partial.json');tmp.write_text(json.dumps(dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest())));os.replace(tmp,receipt);hit=False
    cache.report.append(dict(label='mesh',hit=hit,elapsed_s=time.perf_counter()-tick,bytes=path.stat().st_size))
    return meshes


def build(config,resolution,*,cache_directory):
    from .config import Material
    from .piezoelectric import PiezoMaterial,read_profile
    cache=ArrayCache(cache_directory);h,b=cached_mesh(config,resolution,cache);root=Path(__file__).resolve().parents[1]
    p=ReusedInitializationPlate(h,b,Material(**config['host_material']),PiezoMaterial.from_profile(read_profile(root/config['material_profile'])),config['ports'],host_budget_bytes=config['host_budget_bytes'],setup_cache=cache)
    p.setup_cache=cache;p.report['setup_cache']=cache.report
    return p
