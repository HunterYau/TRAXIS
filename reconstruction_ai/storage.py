"""Bounded, thread-safe, AI-process RAM reuse with file-identity invalidation."""
from collections import OrderedDict
import threading
import numpy as np
import torch
from .audit import sha


def payload_bytes(value):
    if isinstance(value,np.ndarray):return value.nbytes
    if isinstance(value,torch.Tensor):return value.numel()*value.element_size()
    if isinstance(value,dict):return sum(payload_bytes(v)+len(str(k)) for k,v in value.items())
    if isinstance(value,(tuple,list)):return sum(payload_bytes(v) for v in value)
    return 128


class BoundedCache:
    def __init__(self,mib=0,max_items=4096):
        if not np.isfinite(mib) or mib<0 or max_items<1:raise ValueError("explicit finite cache bounds required")
        self.limit=int(mib*1024**2);self.max_items=max_items;self.bytes=0
        self.data=OrderedDict();self.lock=threading.RLock();self.hits=0;self.misses=0
        self.stripes=[threading.RLock() for _ in range(64)]

    def get(self,key):
        with self.lock:
            if key not in self.data:self.misses+=1;return None
            self.hits+=1;self.data.move_to_end(key);return self.data[key][0]

    def put(self,key,value):
        size=payload_bytes(value)
        if not self.limit or size>self.limit:return value
        with self.lock:
            if key in self.data:self.bytes-=self.data.pop(key)[1]
            while self.data and (self.bytes+size>self.limit or len(self.data)>=self.max_items):
                _,(_,old)=self.data.popitem(last=False);self.bytes-=old
            self.data[key]=(value,size);self.bytes+=size
        return value

    def stats(self):
        with self.lock:return {"payload_bytes":self.bytes,"payload_limit_bytes":self.limit,"items":len(self.data),"hits":self.hits,"misses":self.misses}

    def compute(self,key,function):
        with self.stripes[hash(key)%len(self.stripes)]:
            value=self.get(key)
            return self.put(key,function()) if value is None else value


class VerifiedArrays:
    def __init__(self,mib=0):
        self.cache=BoundedCache(mib);self.verified=OrderedDict();self.lock=threading.RLock()
        self.stripes=[threading.Lock() for _ in range(64)];self.hash_checks=0

    @staticmethod
    def identity(path):
        s=path.stat();return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)

    def read(self,path,expected):
        # A bounded stripe table prevents unlimited per-file-lock metadata.
        with self.stripes[hash(str(path))%len(self.stripes)]:
            identity=self.identity(path);key=(str(path),expected,identity)
            value=self.cache.get(key)
            if value is not None:return value
            with self.lock:verified=self.verified.get(str(path))==(expected,identity)
            if not verified:
                digest=sha(path)
                if self.identity(path)!=identity:raise ValueError("dataset changed while hashing")
                with self.lock:self.hash_checks+=1
                if digest!=expected:raise ValueError(f"checksum mismatch: {path.name}")
                with self.lock:
                    self.verified[str(path)]=(expected,identity);self.verified.move_to_end(str(path))
                    while len(self.verified)>65536:self.verified.popitem(last=False)
            array=np.load(path,allow_pickle=False,mmap_mode="r")
            if self.identity(path)!=identity:raise ValueError("dataset changed while loading")
            if array.nbytes<=self.cache.limit:
                array=np.array(array,copy=True);array.setflags(write=False)
                return self.cache.put(key,array)
            return array
