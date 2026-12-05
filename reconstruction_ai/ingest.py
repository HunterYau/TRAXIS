"""Explicit, bounded public-array conversion; no guessed labels, units or axes."""
import argparse
import copy
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy.io import loadmat,whosmat

from .adapters import put_array
from .audit import ROOT,sha
from .data import Dataset
from .train import ai_output,save_json


class ArrayReader:
    def __init__(self,root,max_mib=128):
        self.root=Path(root).resolve(); self.limit=max_mib*1024**2; self.hashes={}
        if not np.isfinite(self.limit) or self.limit<=0:raise ValueError("positive finite ingestion memory bound required")

    def read(self,ref):
        path=(self.root/ref["source"]).resolve()
        if not path.is_relative_to(self.root): raise ValueError("source reference escapes mapping directory")
        project=ROOT.parent.parent
        if not path.is_relative_to(project) or (path.is_relative_to(project/".worktrees") and not path.is_relative_to(ROOT)):
            raise ValueError("source reads must stay inside this project and outside other worktrees")
        # Caller can use a mapping colocated with read-only source files. No
        # source-side cache/metadata/temporary file is written.
        expected=ref.get("sha256")
        if not expected or len(expected)!=64: raise ValueError("each source needs an explicit SHA-256")
        if path not in self.hashes: self.hashes[path]=sha(path)
        if self.hashes[path]!=expected: raise ValueError("source checksum mismatch")
        index=tuple(slice(None) if i is None else int(i) for i in ref.get("index",[]))
        suffix=path.suffix.lower()
        if suffix==".npy":
            a=np.load(path,allow_pickle=False,mmap_mode="r")
            selected=a[index] if index else a
            if selected.nbytes>self.limit: raise MemoryError("selected NPY data exceeds conversion bound")
            result=np.array(selected,copy=True)
        elif suffix in (".h5",".hdf5") or ref.get("format")=="mat73":
            try: import h5py
            except ImportError as error: raise RuntimeError("HDF5/MAT v7.3 requires h5py in an AI-only environment") from error
            with h5py.File(path,"r") as f:
                dataset=f[ref["variable"]]
                if dataset.dtype.kind not in "biuf":raise ValueError("HDF5 selector must identify real numeric data, not references/variable objects")
                selectors=list(ref.get("index",[]))
                if len(selectors)>dataset.ndim:raise ValueError("too many source axis indices")
                selectors += [None]*(dataset.ndim-len(selectors))
                shape=[n for n,i in zip(dataset.shape,selectors) if i is None]
                if np.prod(shape,dtype=float)*dataset.dtype.itemsize>self.limit: raise MemoryError("selected HDF5 data exceeds conversion bound")
                result=np.asarray(dataset[index] if index else dataset[...])
        elif suffix==".npz":
            name=ref["variable"]
            with zipfile.ZipFile(path) as z:
                entry=z.getinfo(name+".npy")
                if entry.file_size>self.limit: raise MemoryError("NPZ variable exceeds bounded conversion; use a streaming source")
                with z.open(entry) as f:
                    version=np.lib.format.read_magic(f)
                    reader=np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0
                    shape,_,dtype=reader(f)
                    declared=np.prod(shape,dtype=float)*dtype.itemsize
                    if dtype.hasobject or declared>self.limit or declared>entry.file_size:
                        raise MemoryError("NPZ header exceeds bounded numeric storage")
            with np.load(path,allow_pickle=False) as f: result=np.array(f[name][index] if index else f[name],copy=True)
        elif suffix==".mat":
            name=ref["variable"]
            info=next((x for x in whosmat(path) if x[0]==name),None)
            if info is None or info[2] in ("struct","cell","object"):
                raise ValueError("MAT nested structures need explicit safe numeric extraction before conversion")
            if np.prod(info[1],dtype=float)*16>self.limit: raise MemoryError("MAT variable exceeds bounded conversion; no large automatic load")
            a=loadmat(path,variable_names=[name],squeeze_me=False)[name]
            result=np.array(a[index] if index else a,copy=True)
        else: raise ValueError("supported sources: numeric NPY/NPZ/MAT and optional HDF5/MAT73")
        if result.nbytes>self.limit or result.dtype.kind not in "biuf": raise MemoryError("selected array exceeds bound or is not real numeric")
        return result


def convert(mapping,output,max_mib=128):
    mapping=Path(mapping).resolve(); spec=json.loads(mapping.read_text())
    out=ai_output(output)
    if out.exists(): raise FileExistsError("preserve prior conversions; choose a fresh AI destination")
    source_root=Path(spec.get("source_root",mapping.parent))
    if not source_root.is_absolute():source_root=mapping.parent/source_root
    reader=ArrayReader(source_root,max_mib)
    samples=copy.deepcopy(spec["samples"])
    # Require reviewed metadata; catalog availability alone is not acceptance.
    for s in samples:
        if s.get("metadata_reviewed") is not True or not s.get("channel_mapping_source"):
            raise ValueError("public conversion requires reviewed metadata and explicit directed channel mapping source")
    out.mkdir(parents=True)
    for si,s in enumerate(samples):
        for ri,r in enumerate(s["records"]):
            for key in ("waveform","baseline"):
                if key in r:
                    a=reader.read(r[key])
                    if a.shape!=(s["n_time"],) or not np.isfinite(a).all(): raise ValueError("source selector must produce one finite trace with declared time length")
                    r[key]=put_array(out,f"s{si}-r{ri}-{key}",a)
        for task,refs in s.get("labels",{}).items():
            for key in ("value","valid"):
                refs[key]=put_array(out,f"s{si}-{task}-{key}",reader.read(refs[key]))
        s["ingestion_mapping_sha256"]=sha(mapping)
    save_json(out/"manifest.json",{"schema_version":2,"samples":samples})
    dataset=Dataset(out/"manifest.json")
    for s in dataset.samples:
        for refs in s.get("labels",{}).values():
            shape=tuple(dataset.read(refs["value"]).shape)
            dataset.labels(s,shape)
            break
    save_json(out/"ingestion.json",{"mapping_sha256":sha(mapping),"source_sha256":{str(k):v for k,v in reader.hashes.items()},
                                 "no_resampling_or_observable_conversion":True,"public_archives_downloaded":False})
    return out/"manifest.json"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mapping",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--max-mib",type=float,default=128);a=p.parse_args()
    print(convert(a.mapping,a.output,a.max_mib))
