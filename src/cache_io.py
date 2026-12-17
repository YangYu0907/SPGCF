"""Atomic array publication and explicit read-only mmap ownership."""
from pathlib import Path
import gc,hashlib,json,os,uuid,warnings
import numpy as np
import torch
PROJECT=Path(__file__).resolve().parents[1]
def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def array_digest(array):
    a=np.ascontiguousarray(array);h=hashlib.sha256();h.update(str(a.shape).encode());h.update(a.dtype.str.encode());raw=memoryview(a).cast('B')
    for start in range(0,len(raw),8*1024*1024):h.update(raw[start:start+8*1024*1024])
    return h.hexdigest()
def atomic_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.partial')
    with temp.open('w',encoding='utf8') as stream:
        json.dump(obj,stream,indent=2,ensure_ascii=False,allow_nan=False);stream.flush();os.fsync(stream.fileno())
    os.replace(temp,path)
def atomic_array(path,shape,fill,dtype=np.float32):
    path=Path(path)
    if not path.resolve().is_relative_to(PROJECT.resolve()):raise ValueError('Cache output must remain in the project directory')
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.partial.npy');arr=np.lib.format.open_memmap(temp,mode='w+',dtype=dtype,shape=shape)
    try:
        fill(arr);flat=arr.reshape(-1)
        for start in range(0,flat.size,2**20):
            if not np.isfinite(flat[start:start+2**20]).all():raise FloatingPointError('Nonfinite cache values: '+str(path))
        del flat;arr.flush()
    finally:arr._mmap.close()
    fd=os.open(temp,os.O_RDWR)
    try:os.fsync(fd)
    finally:os.close(fd)
    digest=file_hash(temp);os.replace(temp,path);stat=path.stat()
    return {'sha256':digest,'size_bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns,'shape':list(shape),'dtype':np.dtype(dtype).str}
def readonly_tensor(path,owners):
    arr=np.load(path,mmap_mode='r',allow_pickle=False)
    if arr.flags.writeable:raise RuntimeError('Completed cache is writable')
    owners.append(arr)
    # Torch views cannot carry a read-only flag. All callers must use out-of-place
    # operations, and drop views before close_owners. Never open a writable map.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='The given NumPy array is not writable')
        return torch.from_numpy(arr)
def close_owners(owners):
    gc.collect()
    for arr in owners:
        if getattr(arr,'_mmap',None) is not None and not arr._mmap.closed:arr._mmap.close()
    owners.clear();gc.collect()
