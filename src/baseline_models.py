"""Auditable baseline adapters for the SPGCF revision.

Upstream definitions are loaded from commit-frozen files. Ports only replace
unavailable sparse backends, not the model equations. See config/upstream.json.
No routine in this module constructs a dense node-by-node tensor.
"""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import ast, math, time, types, sys, hashlib, json, gc
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import Parameter, init
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, GCN2Conv, SAGEConv, MessagePassing, JumpingKnowledge
from torch_geometric.utils import to_undirected, remove_self_loops, softmax, add_self_loops, get_laplacian
from torch_geometric.nn.conv.gcn_conv import gcn_norm
torch.set_num_threads(8)
SOURCES = ROOT/'upstream'
BASELINE_MMAP_OWNERS=[]


def readonly_baseline_cache(model,bundle,variant,builder):
    """Versioned label-free static arrays, atomically built and mmap='r'."""
    from cache_io import atomic_json,atomic_array,array_digest,file_hash,readonly_tensor
    signature={'schema':4,'variant':json.loads(json.dumps(variant)),
        'x':array_digest(bundle['x'].detach().cpu().numpy()),
        'edges':array_digest(bundle['edge_index'].detach().cpu().numpy()),
        'adapter_sha256':file_hash(__file__)}
    key=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()[:24]
    folder=ROOT/'cache/baselines'/model/(bundle.get('name','graph')+'_'+key)
    marker=folder/'complete.json';reuse=False;record=None
    if marker.exists():
        try:
            record=json.loads(marker.read_text(encoding='utf8'));reuse=record.get('signature')==signature and record.get('status')=='complete'
            for name,item in record.get('files',{}).items():
                path=folder/(name+'.npy')
                if not path.exists():reuse=False;break
                stat=path.stat()
                if stat.st_size!=item['size_bytes'] or stat.st_mtime_ns!=item['mtime_ns']:
                    if file_hash(path)!=item['sha256']:reuse=False;break
        except (OSError,ValueError,KeyError):reuse=False
    if not reuse:
        folder.mkdir(parents=True,exist_ok=True);values=builder();files={}
        for name,tensor in values.items():
            array=tensor.detach().cpu().numpy()
            files[name]=atomic_array(folder/(name+'.npy'),array.shape,lambda out,value=array:out.__setitem__(slice(None),value),dtype=array.dtype)
        del values,tensor,array;gc.collect()
        record={'status':'complete','signature':signature,'files':files,'read_mode':'r'};atomic_json(marker,record)
    arrays={name:readonly_tensor(folder/(name+'.npy'),BASELINE_MMAP_OWNERS) for name in record['files']}
    return arrays,{'precompute_cache':str(folder),'cache_reused':reuse,'read_mode':'r','cache_schema':'baseline_readonly_npy'}


def release_baseline_caches():
    """Call after all baseline models/graphs using the mapped arrays are gone."""
    from cache_io import close_owners
    close_owners(BASELINE_MMAP_OWNERS)


def cache_path(model,bundle,variant):
    """Label-free cache keyed by actual feature/edge bytes, shared across splits."""
    dig=hashlib.sha256()
    for key in ['x','edge_index']:
        arr=bundle[key].detach().cpu().contiguous().numpy();dig.update(memoryview(arr).cast('B'))
    dig.update(str(variant).encode())
    folder=ROOT/'cache/baselines'/model;folder.mkdir(parents=True,exist_ok=True)
    return folder/(bundle.get('name','graph')+'_'+dig.hexdigest()[:20]+'.pt')


def sparse_tensor(a):
    a = a.tocoo().astype(np.float32)
    return torch.sparse_coo_tensor(torch.from_numpy(np.vstack([a.row,a.col]).astype(np.int64)), torch.from_numpy(a.data), a.shape).coalesce()


def native_adjt(edge_index,n):
    """Unweighted incoming CSR; PyG retains its own exact GCN normalization."""
    ei,_=remove_self_loops(edge_index)
    return torch.sparse_coo_tensor(ei.flip(0),torch.ones(ei.shape[1]),(n,n)).coalesce().to_sparse_csr()


def adjacency(edge_index, n, loops=True, symmetric=True, norm='sym', transpose=False):
    ei=edge_index.cpu().numpy()
    a=sp.csr_matrix((np.ones(ei.shape[1],np.float32),(ei[0],ei[1])),shape=(n,n))
    a.data[:]=1
    if symmetric: a=a.maximum(a.T)
    a.setdiag(0); a.eliminate_zeros()
    if loops: a=a+sp.eye(n,format='csr',dtype=np.float32)
    if transpose: a=a.T.tocsr()
    if norm=='sym':
        deg=np.asarray(a.sum(1)).ravel(); di=np.maximum(deg,1)**-.5
        a=sp.diags(di)@a@sp.diags(di)
    elif norm=='row':
        a=sp.diags(1/np.maximum(np.asarray(a.sum(1)).ravel(),1))@a
    elif norm=='dir':
        dr=np.asarray(a.sum(1)).ravel(); dc=np.asarray(a.sum(0)).ravel()
        a=sp.diags(np.maximum(dr,1)**-.5)@a@sp.diags(np.maximum(dc,1)**-.5)
    return a.tocsr()


class _SparseCompat:
    """Only the COO-construction surface used by official LINKX/LSGNN."""
    def __init__(self,row,col,sparse_sizes,value=None):
        self.t=torch.sparse_coo_tensor(torch.stack([row,col]),torch.ones(row.numel()) if value is None else value,sparse_sizes).coalesce()
    def to_torch_sparse_coo_tensor(self): return self.t


def scatter_mean(src,index,out=None,dim_size=None):
    n=out.shape[0] if out is not None else (int(index.max())+1 if dim_size is None else dim_size)
    result=src.new_zeros((n,)+src.shape[1:]).index_add(0,index,src)
    count=src.new_zeros(n).index_add(0,index,torch.ones(index.numel(),device=src.device))
    return result/count.clamp_min(1).reshape((n,)+(1,)*(src.ndim-1))


def cheby(k,x): return math.cos(k*math.acos(max(-1.,min(1.,x))))


_MODULES={}
def upstream(repo,path,names=None,extra=None):
    """Execute inspected top-level definitions only; skip training, I/O, imports.
    Original source remains unmodified, and its SHA256 is in config/upstream.json.
    """
    key=(repo,path,tuple(names or []))
    if key in _MODULES: return _MODULES[key]
    p=SOURCES/repo/path
    locked=json.loads((ROOT/'config/upstream.json').read_bytes())[repo]['files'][path]
    if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()!=locked:
        raise RuntimeError(f'Run python tools/fetch_baselines.py {repo} to restore the reference code.')
    tree=ast.parse(p.read_text(encoding='utf8'))
    body=[s for s in tree.body if isinstance(s,(ast.ClassDef,ast.FunctionDef)) and (names is None or s.name in names)]
    mod=types.ModuleType('frozen_'+repo+'_'+Path(path).stem)
    mod.__file__=str(p)
    sys.modules[mod.__name__]=mod
    mod.__dict__.update(dict(torch=torch,th=torch,nn=nn,F=F,np=np,math=math,Parameter=Parameter,Linear=nn.Linear,Module=nn.Module,ModuleList=nn.ModuleList,init=init,GCNConv=GCNConv,GATConv=GATConv,GCN2Conv=GCN2Conv,SAGEConv=SAGEConv,MessagePassing=MessagePassing,JumpingKnowledge=JumpingKnowledge,gcn_norm=gcn_norm,get_laplacian=get_laplacian,add_self_loops=add_self_loops,scatter_mean=scatter_mean,matmul=torch.sparse.mm,SparseTensor=_SparseCompat,cheby=cheby,device=torch.device('cpu')))
    if extra:mod.__dict__.update(extra)
    exec(compile(ast.Module(body=body,type_ignores=[]),str(p),'exec'),mod.__dict__)
    _MODULES[key]=mod
    return mod


class Baseline(nn.Module):
    unsupervised=False
    def __init__(self,bundle,cfg):
        super().__init__(); self.bundle=bundle; self.cfg=cfg
        self.n,self.d=bundle['x'].shape; self.c=int(bundle['num_classes'])
        self.hidden=int(cfg.get('hidden',64)); self.dropout=float(cfg.get('dropout',.5)); self.last_embedding=None
        self.precompute_s=0.;self.implementation_notes=[]
    def prepare(self): return self
    def encode(self,x,edge_index):
        self.forward(x,edge_index)
        return self.last_embedding.detach()


class MLP(Baseline):
    def __init__(self,bundle,cfg):
        super().__init__(bundle,cfg);self.lin1=nn.Linear(self.d,self.hidden);self.lin2=nn.Linear(self.hidden,self.c)
    def forward(self,x,edge_index,aux=None):
        x=F.relu(self.lin1(F.dropout(x,self.dropout,self.training)));self.last_embedding=x
        return self.lin2(F.dropout(x,self.dropout,self.training))


class GCN(Baseline):
    def __init__(self,bundle,cfg):
        super().__init__(bundle,cfg)
        layers=int(cfg.get('layers',2));dims=[self.d]+[self.hidden]*(layers-1)+[self.c]
        self.linears=nn.ModuleList([nn.Linear(a,b,bias=False) for a,b in zip(dims[:-1],dims[1:])])
        self.biases=nn.ParameterList([Parameter(torch.zeros(b)) for b in dims[1:]])
        self.a=sparse_tensor(adjacency(bundle['edge_index'],self.n))
    def forward(self,x,edge_index,aux=None):
        for i,(lin,bias) in enumerate(zip(self.linears,self.biases)):
            x=F.dropout(x,self.dropout,self.training)
            x=torch.sparse.mm(self.a,lin(x))+bias
            if i<len(self.linears)-1:x=F.relu(x);self.last_embedding=x
        if self.last_embedding is None:self.last_embedding=x
        return x


class GAT(Baseline):
    def __init__(self,bundle,cfg):
        super().__init__(bundle,cfg);heads=int(cfg.get('heads',4));width=max(1,self.hidden//heads)
        self.ei=to_undirected(bundle['edge_index'],num_nodes=self.n)
        depth=int(cfg.get('layers',2))
        self.convs=nn.ModuleList([GATConv(self.d,width,heads=heads,dropout=self.dropout)])
        for _ in range(max(0,depth-2)):self.convs.append(GATConv(width*heads,width,heads=heads,dropout=self.dropout))
        self.convs.append(GATConv(width*heads,self.c,heads=1,concat=False,dropout=self.dropout))
    def forward(self,x,edge_index,aux=None):
        for conv in self.convs[:-1]:x=F.elu(conv(F.dropout(x,self.dropout,self.training),self.ei))
        self.last_embedding=x
        return self.convs[-1](F.dropout(x,self.dropout,self.training),self.ei)


class MixHop(Baseline):
    def __init__(self,bundle,cfg):
        super().__init__(bundle,cfg);self.a=sparse_tensor(adjacency(bundle['edge_index'],self.n))
        self.l1=nn.ModuleList([nn.Linear(self.d,self.hidden,bias=False) for _ in range(3)])
        self.l2=nn.ModuleList([nn.Linear(3*self.hidden,self.hidden,bias=False) for _ in range(3)])
        self.bn1=nn.BatchNorm1d(3*self.hidden);self.bn2=nn.BatchNorm1d(3*self.hidden);self.out=nn.Linear(3*self.hidden,self.c)
    def layer(self,x,lins):
        ys=[]
        for k,lin in enumerate(lins):
            z=lin(x)
            for _ in range(k):z=torch.sparse.mm(self.a,z)
            ys.append(z)
        return torch.cat(ys,1)
    def forward(self,x,edge_index,aux=None):
        x=F.dropout(F.relu(self.bn1(self.layer(x,self.l1))),self.dropout,self.training)
        x=F.relu(self.bn2(self.layer(x,self.l2)));self.last_embedding=x
        return self.out(F.dropout(x,self.dropout,self.training))


class GCNII(Baseline):
    def __init__(self,bundle,cfg):
        super().__init__(bundle,cfg);self.ei=to_undirected(bundle['edge_index'],num_nodes=self.n)
        if cfg.get('sparse_encoder'):self.ei=native_adjt(self.ei,self.n)
        self.lin1=nn.Linear(self.d,self.hidden);self.lin2=nn.Linear(self.hidden,self.c)
        self.convs=nn.ModuleList([GCN2Conv(self.hidden,alpha=cfg.get('alpha',.1),theta=cfg.get('theta',.5),layer=i+1,cached=True) for i in range(int(cfg.get('layers',16)))])
    def forward(self,x,edge_index,aux=None):
        x0=F.relu(self.lin1(F.dropout(x,self.dropout,self.training)));x=x0
        for conv in self.convs:x=F.relu(conv(F.dropout(x,self.dropout,self.training),x0,self.ei))
        self.last_embedding=x
        return self.lin2(F.dropout(x,self.dropout,self.training))


class GPRGNN(MLP):
    def __init__(self,bundle,cfg):
        super().__init__(bundle,cfg);self.k=int(cfg.get('K',10));alpha=cfg.get('alpha',.1)
        weights=alpha*(1-alpha)**np.arange(self.k+1);weights[-1]=(1-alpha)**self.k
        self.coeff=Parameter(torch.tensor(weights,dtype=torch.float32));self.a=sparse_tensor(adjacency(bundle['edge_index'],self.n))
    def forward(self,x,edge_index,aux=None):
        x=super().forward(x,edge_index);x=F.dropout(x,self.cfg.get('dprate',.5),self.training)
        out=self.coeff[0]*x
        for k in range(self.k):x=torch.sparse.mm(self.a,x);out=out+self.coeff[k+1]*x
        return out


class ChebNetII(MLP):
    def __init__(self,bundle,cfg):
        super().__init__(bundle,cfg);self.k=int(cfg.get('K',10));self.temp=Parameter(torch.ones(self.k+1))
        self.neg_a=sparse_tensor(-adjacency(bundle['edge_index'],self.n,loops=False))
        nodes=torch.cos((self.k-torch.arange(self.k+1)+.5)*math.pi/(self.k+1))
        self.register_buffer('dct',torch.stack([torch.cos(i*torch.acos(nodes)) for i in range(self.k+1)])*2/(self.k+1))
    def propagate(self,x):
        co=self.dct@F.relu(self.temp);t0=x;t1=torch.sparse.mm(self.neg_a,x);out=co[0]/2*t0+co[1]*t1
        for i in range(2,self.k+1):t2=2*torch.sparse.mm(self.neg_a,t1)-t0;out=out+co[i]*t2;t0,t1=t1,t2
        return out
    def forward(self,x,edge_index,aux=None):return self.propagate(F.dropout(super().forward(x,edge_index),self.cfg.get('dprate',.5),self.training))


class _DiskSymmetricSpMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,operator):
        ctx.operator=operator
        return operator.multiply(x)
    @staticmethod
    def backward(ctx,grad):
        # Exclusive binary two-hop support and symmetric normalization are symmetric.
        return ctx.operator.multiply(grad),None


class _DiskTwoHop:
    """Exact binary A^2 minus one-hop/self edges; CSR indices stay on E disk.

    Only a bounded row block is multiplied or materialized at any time. The
    backward uses the same symmetric operator, retaining no edgewise autograd
    tensors. This is a storage change, not neighbor sampling or truncation.
    """
    def __init__(self,a,folder):
        folder.mkdir(parents=True,exist_ok=True);marker=folder/'complete.json';n=a.shape[0]
        if not marker.exists():
            ptr=np.zeros(n+1,dtype=np.int64);degrees=np.zeros(n,dtype=np.float32);total=0
            # At most 128*N potential entries even for a complete two-hop block.
            with (folder/'indices.bin').open('wb') as stream:
                for start in range(0,n,128):
                    end=min(n,start+128);b=(a[start:end]@a).tocsr();b.data[:]=1
                    b=b-b.multiply(a[start:end]);rows=np.arange(end-start);b[rows,start+rows]=0
                    b.eliminate_zeros();b.sort_indices()
                    b.indices.astype(np.int32,copy=False).tofile(stream)
                    ptr[start+1:end+1]=total+b.indptr[1:];degrees[start:end]=np.diff(b.indptr);total+=b.nnz
            np.save(folder/'indptr.npy',ptr);np.save(folder/'inverse_degree.npy',np.maximum(degrees,1)**-.5)
            marker.write_text(json.dumps({'n':n,'nnz':total,'format':'binary CSR int32 columns; exact exclusive two-hop v1'}),encoding='utf8')
        meta=json.loads(marker.read_text(encoding='utf8'));self.n=n;self.nnz=int(meta['nnz']);self.folder=folder
        if int(meta['n'])!=n:raise ValueError('Invalid H2GCN cache dimensions')
        self.ptr=np.load(folder/'indptr.npy',mmap_mode='r');self.di=np.load(folder/'inverse_degree.npy',mmap_mode='r')
        self.indices=np.memmap(folder/'indices.bin',mode='r',dtype=np.int32,shape=(self.nnz,)) if self.nnz else np.empty(0,dtype=np.int32)
    def multiply(self,x):
        xx=x.detach().contiguous().numpy();normalized=xx*self.di[:,None];out=np.empty_like(xx);start=0
        while start<self.n:
            # Bound sparse values and output workspace; each isolated row always advances.
            end=min(self.n,start+2048,max(start+1,int(np.searchsorted(self.ptr,int(self.ptr[start])+1000000,side='right')-1)))
            first,last=int(self.ptr[start]),int(self.ptr[end]);indices=self.indices[first:last]
            block=sp.csr_matrix((np.ones(last-first,dtype=xx.dtype),indices,self.ptr[start:end+1]-first),shape=(end-start,self.n))
            out[start:end]=block.dot(normalized)*self.di[start:end,None];start=end
        return torch.from_numpy(out)
    def apply(self,x):return _DiskSymmetricSpMM.apply(x,self)


class H2GCN(Baseline):
    def __init__(self,bundle,cfg):
        super().__init__(bundle,cfg);self.k=int(cfg.get('layers',2));self.lin=nn.Linear(self.d,self.hidden,bias=False)
        self.out=nn.Linear((2**(self.k+1)-1)*self.hidden,self.c,bias=False)
    def prepare(self):
        a=adjacency(self.bundle['edge_index'],self.n,loops=False,norm=None);a.data[:]=1
        if self.n>20000 or self.cfg.get('h2_stream',False):
            d=np.maximum(np.asarray(a.sum(1)).ravel(),1)**-.5;self.a1=sparse_tensor(sp.diags(d)@a@sp.diags(d))
            folder=cache_path('H2GCN',self.bundle,'exclusive-binary-twohop-v1').with_suffix('')
            self.a2_disk=_DiskTwoHop(a,folder);self.a2=None
            self.implementation_notes.append({'two_hop_storage':'exact disk-backed CSR; no neighbor truncation','two_hop_nnz':self.a2_disk.nnz,'cache':str(folder),'backward':'same symmetric sparse operator'})
            return self
        self.a2_disk=None
        # Row blocks avoid an unrestricted temporary sparse A^2 on large graphs.
        blocks=[]
        for start in range(0,self.n,1024):
            b=(a[start:start+1024]@a).tocsr();b.data[:]=1
            b=b-b.multiply(a[start:start+1024]);rows=np.arange(b.shape[0]);b[rows,start+rows]=0;b.eliminate_zeros();blocks.append(b)
        a2=sp.vstack(blocks,format='csr');del blocks
        def normalized(q):
            d=np.maximum(np.asarray(q.sum(1)).ravel(),1)**-.5
            return sparse_tensor(sp.diags(d)@q@sp.diags(d))
        self.a1,self.a2=normalized(a),normalized(a2)
        return self
    def forward(self,x,edge_index,aux=None):
        x=F.relu(self.lin(x));outs=[x]
        for _ in range(self.k):x=torch.cat([torch.sparse.mm(self.a1,x),self.a2_disk.apply(x) if self.a2_disk is not None else torch.sparse.mm(self.a2,x)],1);outs.append(x)
        x=torch.cat(outs,1);self.last_embedding=x
        return self.out(F.dropout(x,self.dropout,self.training))


class LINKX(Baseline):
    def __init__(self,bundle,cfg):
        super().__init__(bundle,cfg)
        mod=upstream('LINKX','models.py',['MLP','LINKX'])
        self.core=mod.LINKX(self.d,self.hidden,self.c,int(cfg.get('layers',2)),self.n,dropout=self.dropout,
            inner_activation=bool(cfg.get('inner_activation',False)),inner_dropout=bool(cfg.get('inner_dropout',False)),
            init_layers_A=int(cfg.get('init_layers_A',1)),init_layers_X=int(cfg.get('init_layers_X',1)))
        self.ei=bundle['edge_index'] if cfg.get('directed',False) else to_undirected(bundle['edge_index'],num_nodes=self.n)
        self.core.mlp_final.register_forward_pre_hook(lambda m,a:setattr(self,'last_embedding',a[0]))
        self.implementation_notes.append('Official configurable LINKX; directed=False symmetrizes edges as the upstream default. Author-default or registered subset settings are distinguished in recipe_note.')
    def forward(self,x,edge_index,aux=None):return self.core(types.SimpleNamespace(graph={'num_nodes':self.n,'node_feat':x,'edge_index':self.ei}))


class ACMGCN(Baseline):
    def __init__(self,bundle,cfg):
        super().__init__(bundle,cfg)
        mod=upstream('ACMGCN','ACM-Pytorch/models/layers.py',['GraphConvolution'])
        self.l1=mod.GraphConvolution(self.d,self.hidden,self.n,'acmgcn',variant=cfg.get('variant',False))
        self.l2=mod.GraphConvolution(self.hidden,self.c,self.n,'acmgcn',variant=cfg.get('variant',False))
        a=adjacency(bundle['edge_index'],self.n,norm='row');self.low=sparse_tensor(a);self.high=sparse_tensor(sp.eye(self.n)-a)
    def forward(self,x,edge_index,aux=None):
        x=self.l1(F.dropout(x,self.dropout,self.training),self.low,self.high,None);self.last_embedding=x
        return self.l2(F.dropout(x,self.dropout,self.training),self.low,self.high,None)


class GloGNN(Baseline):
    def __init__(self,bundle,cfg):
        super().__init__(bundle,cfg)
        mod=upstream('GloGNN','large-scale/models.py',['MLPNORM'])
        self.core=mod.MLPNORM(self.n,self.d,self.hidden,self.c,self.dropout,cfg.get('alpha',1.),cfg.get('beta',1.),cfg.get('gamma',.1),cfg.get('delta',.5),1,int(cfg.get('norm_layers',2)),int(cfg.get('orders',2)),2,'cpu')
        self.core.reset_parameters();self.core.float()
        if cfg.get('glognn_variant')=='small':
            # small-scale/main.py MLP_NORM has one feature/adjacency hidden layer.
            # Reuse its identical class-space normalization from frozen MLPNORM;
            # omit the unused dense nodes_eye allocated by the original script.
            self.core.fc3=nn.Identity()
            def small_forward(core,x,adj):
                h=F.relu(core.delta*core.fc1(x)+(1-core.delta)*core.fc4(adj))
                z=core.fc2(F.dropout(h,core.dropout,training=core.training));h0=z
                for _ in range(core.norm_layers):z=core.norm(z,h0,adj)
                return z
            self.core.forward=types.MethodType(small_forward,self.core)
        self.a=sparse_tensor(adjacency(bundle['edge_index'],self.n,norm='row'))
        if cfg.get('precision')=='float64':
            self.core.double();self.a=self.a.double()
            for key in ['alpha','beta','gamma','delta','class_eye']:setattr(self.core,key,getattr(self.core,key).double())
        self.implementation_notes.append({'variant':cfg.get('glognn_variant','large'),'precision':cfg.get('precision','float32'),'norm_evaluation':'original class-space inverse; float64 is the small-scale authors default'})
        self.core.fc2.register_forward_pre_hook(lambda m,a:setattr(self,'last_embedding',a[0]))
    def forward(self,x,edge_index,aux=None):return self.core(x.to(self.a.dtype),self.a)


class GGCN(Baseline):
    def __init__(self,bundle,cfg):
        super().__init__(bundle,cfg)
        mod=upstream('GloGNN','large-scale/models.py',['GGCNlayer_SP','GGCN'])
        self.core=mod.GGCN(self.d,int(cfg.get('layers',3)),self.hidden,self.c,self.dropout,.5,2,'cpu',use_sparse=True)
        self.a=sparse_tensor(adjacency(bundle['edge_index'],self.n));ii=self.a.indices();vv=self.a.values();diag=torch.zeros(self.n);m=ii[0]==ii[1];diag[ii[0,m]]=vv[m]
        self.core.degree_precompute=torch.sparse_coo_tensor(ii,diag[ii[0]]/vv-1,self.a.shape).coalesce()
        def chunk_att(layer,a,h):
            ix=a.indices();cos=[]
            for s,t in zip(ix[0].split(20000),ix[1].split(20000)):cos.append(F.cosine_similarity(h[s],h[t]))
            v=torch.cat(cos);return torch.sparse_coo_tensor(ix,F.relu(v),a.shape).coalesce(),torch.sparse_coo_tensor(ix,-F.relu(-v),a.shape).coalesce()
        for conv in self.core.convs:conv.get_sparse_att=types.MethodType(chunk_att,conv)
        self.core.convs[-1].register_forward_pre_hook(lambda m,a:setattr(self,'last_embedding',a[0]))
    def forward(self,x,edge_index,aux=None):return self.core(x,self.a)


def _dir_norm_native(adj,norm):
    """Exact official Dout^-1/2 A Din^-1/2 with native COO storage.

    Preserve the supplied edges, including any observed self edges. The
    official default adds no self loops; it does not delete existing ones.
    """
    if norm!='dir':raise ValueError('DirGCN requests directed normalization only')
    a=adj.t if isinstance(adj,_SparseCompat) else adj
    a=a.coalesce();index=a.indices();value=a.values();n=a.shape[0]
    out=value.new_zeros(n).index_add(0,index[0],value)
    inc=value.new_zeros(n).index_add(0,index[1],value)
    oi=torch.where(out>0,out.clamp_min(1e-30).rsqrt(),torch.zeros_like(out))
    ii=torch.where(inc>0,inc.clamp_min(1e-30).rsqrt(),torch.zeros_like(inc))
    return torch.sparse_coo_tensor(index,value*oi[index[0]]*ii[index[1]],a.shape).coalesce()


class DirGNN(Baseline):
    def __init__(self,bundle,cfg):
        super().__init__(bundle,cfg)
        mod=upstream('DirGNN','src/model.py',['get_conv','DirGCNConv','DirSageConv','DirGATConv','GNN'],extra={'get_norm_adj':_dir_norm_native})
        jk=cfg.get('jumping_knowledge','max')
        if jk in (None,False,'none'):jk=None
        self.conv_type=cfg.get('conv_type','dir-gcn');self.ei=bundle['edge_index']
        self.core=mod.GNN(self.d,self.c,self.hidden,num_layers=int(cfg.get('layers',3)),dropout=self.dropout,
            conv_type=self.conv_type,jumping_knowledge=jk,normalize=bool(cfg.get('normalize',False)),
            alpha=float(cfg.get('alpha',.5)),learn_alpha=bool(cfg.get('learn_alpha',False)))
        if jk is not None:self.core.lin.register_forward_pre_hook(lambda m,a:setattr(self,'last_embedding',a[0]))
        else:self.core.convs[-1].register_forward_pre_hook(lambda m,a:setattr(self,'last_embedding',a[0]))
        self.implementation_notes.append('Unmodified official GNN forward, depth, JK, feature normalization and alpha semantics; only torch_sparse directed normalization is replaced by equivalent native COO. No graph preprocessing adds self loops; convolution-specific upstream behavior is preserved.')
    def prepare(self):
        if self.conv_type=='dir-gcn':
            src,tgt=self.ei
            self.adj_norm=_dir_norm_native(_SparseCompat(src,tgt,(self.n,self.n)),'dir')
            self.adj_t_norm=_dir_norm_native(_SparseCompat(tgt,src,(self.n,self.n)),'dir')
            for conv in self.core.convs:conv.adj_norm=self.adj_norm;conv.adj_t_norm=self.adj_t_norm
        return self
    def forward(self,x,edge_index,aux=None):
        if self.conv_type=='dir-gcn' and self.adj_norm.dtype!=x.dtype:
            self.adj_norm=self.adj_norm.to(dtype=x.dtype);self.adj_t_norm=self.adj_t_norm.to(dtype=x.dtype)
            for conv in self.core.convs:conv.adj_norm=self.adj_norm;conv.adj_t_norm=self.adj_t_norm
        return self.core(x,self.ei)


class LSGNN(Baseline):
    def __init__(self,bundle,cfg):
        super().__init__(bundle,cfg)
        mod=upstream('LSGNN','v2/model.py',['LSGNN'])
        cc={'hidden_channels':self.hidden,'num_reduce_layers':int(cfg.get('num_reduce_layers',1)),
            'K':int(cfg.get('K',5)),'beta':cfg.get('beta',1.),'gamma':cfg.get('gamma',.5),
            'method':cfg.get('distance_method','norm2'),'dropout':self.dropout,'A_embed':bool(cfg.get('A_embed',False)),
            'out_mlp':bool(cfg.get('out_mlp',False)),'out_norm':bool(cfg.get('out_norm',True)),'irdc':bool(cfg.get('irdc',True))}
        if cc['A_embed']:raise ValueError('Dense adjacency embedding is outside the registered memory-safe author configurations')
        self.core=mod.LSGNN(self.d,self.c,cc,self.n,ds=bundle.get('name','cora'))
        self.core.out_linear.register_forward_pre_hook(lambda m,a:setattr(self,'last_embedding',a[0]))
    def prepare(self):
        x=F.normalize(self.bundle['x'],p=2,dim=-1);ei=self.bundle['edge_index']
        undirected=bool(self.cfg.get('lsgnn_undirected',False));transposed=bool(self.cfg.get('lsgnn_transposed',True))
        if undirected:ei=to_undirected(ei,num_nodes=self.n)
        self.xn=x;self.ei=ei
        def build():
            distance=x.new_empty((ei.shape[1],2));start=0
            chunk=max(1,min(20000,32*1024*1024//max(12*x.shape[1],1)))
            for s,t in zip(ei[0].split(chunk),ei[1].split(chunk)):
                v=torch.linalg.vector_norm(x[s]-x[t],dim=1) if self.core.method=='norm2' else (x[s]*x[t]).sum(1)
                distance[start:start+len(s)]=torch.stack([v,v.square()],1);start+=len(s)
            # Literal v2/utils.cal_filter orientation, including row degrees.
            filter_edges,_=remove_self_loops(ei);ix=filter_edges.numpy()
            if not transposed:ix=ix[::-1].copy()
            a=sp.csr_matrix((np.ones(ix.shape[1],np.float32),(ix[0],ix[1])),shape=(self.n,self.n))
            deg=np.asarray((a+sp.eye(self.n)).sum(1)).ravel();di=sp.diags(deg**-.5);dad=di@a@di;b=self.core.beta
            fl,fh=sparse_tensor(b*sp.eye(self.n)+dad),sparse_tensor((1-b)*sp.eye(self.n)-dad)
            with torch.no_grad():stack=self.core.prop(x,(fl,fh))
            return {'dist':distance,'stack':stack}
        variant=(self.core.K,self.core.beta,self.core.gamma,self.core.config['irdc'],self.core.method,undirected,transposed)
        arrays,info=readonly_baseline_cache('LSGNN',self.bundle,variant,build)
        self.dist=arrays['dist'];self.stack=arrays['stack'];self.implementation_notes.append(info)
        self.implementation_notes.append({'LSGNN_author_preprocessing':{'undirected':undirected,'transposed':transposed},
            'edge_semantics':'LocalSim retains observed self edges; cal_filter removes self edges only for propagation. Shared L2 features and fixed masks are retained.'})
        return self
    def forward(self,x,edge_index,aux=None):return self.core(self.xn,self.ei,self.dist,self.stack)


class SGFormer(Baseline):
    def __init__(self,bundle,cfg):
        super().__init__(bundle,cfg)
        gmod=upstream('SGFormer','medium/models.py',['GCN'])
        mod=upstream('SGFormer','medium/ours.py',['full_attention_conv','TransConvLayer','TransConv','SGFormer'])
        gnn=gmod.GCN(self.d,self.hidden,self.hidden,num_layers=2,dropout=self.dropout,use_bn=True)
        self.core=mod.SGFormer(self.d,self.hidden,self.c,num_layers=1,num_heads=1,dropout=self.dropout,gnn=gnn,graph_weight=cfg.get('graph_weight',.8))
        self.ei=to_undirected(bundle['edge_index'],num_nodes=self.n)
        self.core.fc.register_forward_pre_hook(lambda m,a:setattr(self,'last_embedding',a[0]))
    def forward(self,x,edge_index,aux=None):return self.core(types.SimpleNamespace(graph={'node_feat':x,'edge_index':self.ei}))


class Polynormer(Baseline):
    def __init__(self,bundle,cfg):
        super().__init__(bundle,cfg)
        mod=upstream('Polynormer','model.py',['GlobalAttn','Polynormer'])
        self.core=mod.Polynormer(self.d,self.hidden,self.c,local_layers=cfg.get('local_layers',3),global_layers=cfg.get('global_layers',2),dropout=self.dropout,global_dropout=self.dropout)
        self.core.reset_parameters();self.core._global=False
        self.ei=to_undirected(bundle['edge_index'],num_nodes=self.n)
        for head in [self.core.pred_local,self.core.pred_global]:head.register_forward_pre_hook(lambda m,a:setattr(self,'last_embedding',a[0]))
    def set_epoch(self,epoch,total):self.core._global=epoch>=int(self.cfg.get('local_epochs',max(1,total//2)))
    def forward(self,x,edge_index,aux=None):return self.core(x,self.ei)


class _Resolvent(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,a,beta,k):
        ctx.a,ctx.beta,ctx.k=a,beta,k
        term=x;out=x.clone()
        for _ in range(k):term=beta*torch.sparse.mm(a,term);out=out+term
        return out
    @staticmethod
    def backward(ctx,grad):
        term=grad;out=grad.clone();at=ctx.a.t()
        for _ in range(ctx.k):term=ctx.beta*torch.sparse.mm(at,term);out=out+term
        return out,None,None,None


class GPFN(Baseline):
    """GCN-Scale1, same resolvent as upstream, matrix-free bounded evaluation.
    beta^({K}+1)/(1-beta) bounds the absolute operator tail on normalized A.
    GCN renormalization uses resolvent row sums, evaluated at the same precision.
    """
    def __init__(self,bundle,cfg):
        super().__init__(bundle,cfg);self.beta=float(cfg.get('beta',.8));self.tol=float(cfg.get('filter_tol',1e-6))
        requested_order=cfg.get('filter_order')
        self.k=int(requested_order) if requested_order is not None else max(1,math.ceil(math.log(self.tol*(1-self.beta))/math.log(self.beta))-1)
        if self.k<1:raise ValueError('GPFN filter_order must be at least 1')
        self.a=sparse_tensor(adjacency(bundle['edge_index'],self.n,loops=False))
        self.lin1=nn.Linear(self.d,self.hidden,bias=False);self.lin2=nn.Linear(self.hidden,self.c,bias=False)
        self.b1=Parameter(torch.zeros(self.hidden));self.b2=Parameter(torch.zeros(self.c))
        self.implementation_notes.append({'family':'GPFN GCN-Scale1','filter':'(I-beta*S)^-1','beta':self.beta,'truncation_order':self.k,'depth_definition':'filter truncation order, not number of GNN layers','order_selection':'explicit depth experiment' if requested_order is not None else 'certified tolerance','absolute_operator_tail_bound':self.beta**(self.k+1)/(1-self.beta),'normalization':'D^-1/2 (F(S)+I) D^-1/2, matching PyG torch-COO GCN normalization','upstream_dense_inverse_replaced_by':'matrix-free Neumann series and exact reverse-mode of same truncation'})
    def prepare(self):
        def build():
            with torch.no_grad():
                deg=_Resolvent.apply(torch.ones(self.n,1),self.a,self.beta,self.k)+1
                di=deg.clamp_min(1e-12).rsqrt();rhs=self.bundle['x']*di
                filtered=di*(_Resolvent.apply(rhs,self.a,self.beta,self.k)+rhs)
            return {'di':di,'filtered_x':filtered}
        arrays,info=readonly_baseline_cache('GPFN',self.bundle,(self.beta,self.k,'add-I-v1'),build)
        self.di=arrays['di'];self.filtered_x=arrays['filtered_x'];self.implementation_notes.append(info)
        return self
    def forward(self,x,edge_index,aux=None):
        h=F.relu(self.lin1(self.filtered_x)+self.b1);self.last_embedding=h
        h=self.lin2(F.dropout(h,self.dropout,self.training))
        rhs=h*self.di
        return self.di*(_Resolvent.apply(rhs,self.a,self.beta,self.k)+rhs)+self.b2


class GRACE(Baseline):
    unsupervised=True
    def __init__(self,bundle,cfg):
        super().__init__(bundle,cfg);mod=upstream('GRACE','model.py',['Encoder','Model'])
        activation=F.relu if cfg.get('activation')=='relu' else nn.PReLU()
        self.core=mod.Model(mod.Encoder(self.d,self.hidden,activation),self.hidden,int(cfg.get('projection_hidden',self.hidden)),cfg.get('tau',.5))
        self.classifier=nn.Linear(self.hidden,self.c);self.ei=to_undirected(bundle['edge_index'],num_nodes=self.n);self.frozen_embedding=None
        self.encoder_ei=native_adjt(self.ei,self.n) if cfg.get('sparse_encoder') else self.ei
    def unsup_loss(self,x,edge_index):
        views=[]
        for er,fr in [(self.cfg.get('drop_edge1',.2),self.cfg.get('drop_feature1',.3)),(self.cfg.get('drop_edge2',.4),self.cfg.get('drop_feature2',.4))]:
            ei=self.ei[:,torch.rand(self.ei.shape[1])>=er];mask=(torch.rand(x.shape[1])>=fr).to(x.dtype)
            graph=native_adjt(ei,self.n) if self.cfg.get('sparse_encoder') else ei
            views.append(self.core.projection(self.core(x*mask,graph)))
        h1,h2=[F.normalize(h,p=2,dim=1) for h in views];b=min(512,self.cfg.get('anchors',256),self.n-1)
        if b<1:raise ValueError('GRACE contrastive loss requires at least two nodes')
        ix=torch.randperm(self.n)[:b]
        # Anchor subsampling with ALL negative nodes: unbiased estimate of the
        # original per-anchor objective, not an in-batch negative surrogate.
        from bounded_contrastive import grace_all_node_loss
        return grace_all_node_loss(h1,h2,ix,temperature=self.core.tau,anchor_chunk=16)
    @torch.no_grad()
    def freeze_embeddings(self,x,edge_index):self.frozen_embedding=self.core(x,self.encoder_ei).detach()
    def forward(self,x,edge_index,aux=None):
        h=self.frozen_embedding if self.frozen_embedding is not None else self.core(x,self.encoder_ei)
        if self.cfg.get('normalize_embedding'):h=F.normalize(h,p=2,dim=1)
        self.last_embedding=h
        return self.classifier(h)


class PolyGCL(Baseline):
    unsupervised=True
    def __init__(self,bundle,cfg):
        super().__init__(bundle,cfg)
        prop=upstream('PolyGCL','ChebnetII_pro.py',['presum_tensor','preminus_tensor','reverse_tensor','ChebnetII_prop'])
        mod=upstream('PolyGCL','model.py',['Discriminator','ChebNetII','Model'],{'ChebnetII_prop':prop.ChebnetII_prop})
        self.core=mod.Model(self.d,self.hidden,int(cfg.get('K',10)),cfg.get('dprate',0.),self.dropout,bool(cfg.get('is_bns',False)),cfg.get('act_fn','prelu'))
        self.classifier=nn.Linear(self.hidden,self.c);self.ei=to_undirected(bundle['edge_index'],num_nodes=self.n);self.frozen_embedding=None
        if cfg.get('bounded_bilinear'):
            # The summary c is shared by all nodes. Associativity avoids the
            # upstream Bilinear backward workspace of size N x hidden x hidden.
            def shared_summary_forward(disc,h1,h2,h3,h4,c):
                wc=disc.fn.weight[0]@c.reshape(-1)
                bias=disc.fn.bias[0] if disc.fn.bias is not None else 0.
                return torch.cat([h@wc+bias for h in [h2,h1,h4,h3]])
            self.core.disc.forward=types.MethodType(shared_summary_forward,self.core.disc)
            self.implementation_notes.append({'bilinear_backend':'h^T W c evaluated as h^T (W c), shared summary c; no N x hidden x hidden workspace'})
        if cfg.get('sparse_poly_propagation'):
            neg_a=sparse_tensor(-adjacency(self.ei,self.n,loops=False))
            if cfg.get('poly_csr'):neg_a=neg_a.to_sparse_csr()
            def native_propagate(layer,edge_index,x,norm,size=None):return torch.sparse.mm(neg_a,x)
            self.core.encoder.prop1.propagate=types.MethodType(native_propagate,self.core.encoder.prop1)
            self.implementation_notes.append({'polynomial_backend':'same normalized -A Chebyshev action by sparse matrix multiplication; avoids edge-by-feature gather; coefficients/constraints remain upstream'})
    def unsup_loss(self,x,edge_index):
        score=self.core(self.ei,x,x[torch.randperm(self.n)])
        targets=torch.cat([torch.ones(2*self.n),torch.zeros(2*self.n)])
        return F.binary_cross_entropy_with_logits(score,targets)
    @torch.no_grad()
    def freeze_embeddings(self,x,edge_index):self.frozen_embedding=self.core.get_embedding(self.ei,x).detach()
    def forward(self,x,edge_index,aux=None):
        h=self.frozen_embedding if self.frozen_embedding is not None else self.core.get_embedding(self.ei,x);self.last_embedding=h
        return self.classifier(h)


class HAN(Baseline):
    """HAN semantic attention on provided target-type metapath graphs."""
    def __init__(self,bundle,cfg):
        super().__init__(bundle,cfg)
        rels=bundle.get('relations') or {}
        self.edges=list(rels.values())
        if not self.edges:raise ValueError('HAN requires explicit metapath relation graphs')
        heads=int(cfg.get('heads',4));width=max(1,self.hidden//heads);self.width=width*heads
        self.gats=nn.ModuleList([GATConv(self.d,width,heads=heads,dropout=self.dropout) for _ in self.edges])
        self.semantic=nn.Sequential(nn.Linear(self.width,128),nn.Tanh(),nn.Linear(128,1,bias=False))
        self.out=nn.Linear(self.width,self.c)
    def forward(self,x,edge_index,aux=None):
        h=torch.stack([F.elu(gat(F.dropout(x,self.dropout,self.training),ei)) for gat,ei in zip(self.gats,self.edges)],1)
        w=torch.softmax(self.semantic(h).mean(0),0);h=(h*w.unsqueeze(0)).sum(1);self.last_embedding=h
        return self.out(h)


class SimpleHGNLayer(nn.Module):
    """DGL myGATConv equations ported to native edge-softmax/scatter.
    Frozen source: SimpleHGN/NC/benchmark/methods/baseline/conv.py.
    """
    def __init__(self,din,dout,heads,ntypes,dropout,residual=False,activation=True,edge_dim=16,alpha=.05):
        super().__init__();self.heads=heads;self.dout=dout;self.dropout=dropout;self.alpha=alpha;self.activation=activation
        self.fc=nn.Linear(din,dout*heads,bias=False);self.edge_emb=nn.Embedding(ntypes,edge_dim)
        self.fc_e=nn.Linear(edge_dim,edge_dim*heads,bias=False)
        self.al=Parameter(torch.empty(1,heads,dout));self.ar=Parameter(torch.empty(1,heads,dout));self.ae=Parameter(torch.empty(1,heads,edge_dim))
        self.res=nn.Linear(din,dout*heads,bias=False) if residual else None
        for param in [self.fc.weight,self.fc_e.weight,self.al,self.ar,self.ae]:nn.init.xavier_normal_(param,gain=nn.init.calculate_gain('relu'))
    def forward(self,x,ei,etype,previous=None):
        x=F.dropout(x,self.dropout,self.training);h=self.fc(x).reshape(len(x),self.heads,self.dout)
        e=self.fc_e(self.edge_emb(etype)).reshape(len(etype),self.heads,-1)
        s,t=ei;score=F.leaky_relu((h*self.al).sum(-1)[s]+(h*self.ar).sum(-1)[t]+(e*self.ae).sum(-1),.2)
        a=F.dropout(softmax(score,t,num_nodes=len(x)),self.dropout,self.training)
        if previous is not None:a=(1-self.alpha)*a+self.alpha*previous
        out=h.new_zeros((len(x),self.heads,self.dout))
        for first in range(0,s.numel(),20000):
            ids=slice(first,first+20000);out=out.index_add(0,t[ids],h[s[ids]]*a[ids].unsqueeze(-1))
        if self.res is not None:out=out+self.res(x).reshape(len(x),self.heads,self.dout)
        if self.activation:out=F.elu(out)
        return out,a.detach()


class SimpleHGN(Baseline):
    def __init__(self,bundle,cfg):
        super().__init__(bundle,cfg)
        if 'hetero_raw' in bundle:raw=bundle['hetero_raw'];target=bundle['target_type']
        elif bundle['name']=='hin_dblp':
            raw=torch.load(ROOT/'data/raw_expanded/dblp/processed/data.pt',weights_only=False,mmap=True)[0];target='author'
        elif bundle['name']=='hin_acm':
            raw=torch.load(ROOT/'data/raw_expanded/hgb/acm/processed/data.pt',weights_only=False,mmap=True)[0];target='paper'
        else:raise ValueError('Simple-HGN requires the original typed graph, not metapath unions')
        self.features=[];self.projections=nn.ModuleList();self.offsets={};offset=0
        for key,value in raw.items():
            if not isinstance(key,str) or key.startswith('_'):continue
            size=int(value['x'].shape[0]) if 'x' in value else int(value['num_nodes']);self.offsets[key]=(offset,size)
            if key==target:feat=bundle['x']
            elif 'x' in value:feat=F.normalize(value['x'].float(),dim=1)
            else:feat=None
            self.features.append(feat)
            self.projections.append(nn.Linear(feat.shape[1],self.hidden) if feat is not None else nn.Embedding(size,self.hidden))
            offset+=size
        edges=[];types_=[];r=0
        for key,value in raw.items():
            if not isinstance(key,tuple):continue
            ei=value['edge_index'].clone();ei[0]+=self.offsets[key[0]][0];ei[1]+=self.offsets[key[-1]][0]
            edges.append(ei);types_.append(torch.full((ei.shape[1],),r,dtype=torch.long));r+=1
        ix=torch.arange(offset);edges.append(torch.stack([ix,ix]));types_.append(torch.full((offset,),r,dtype=torch.long))
        self.edges=torch.cat(edges,1);self.etypes=torch.cat(types_);self.target_start,self.target_count=self.offsets[target]
        if self.target_count!=self.n:raise ValueError('Typed graph target-node count does not match evaluation bundle')
        heads=int(cfg.get('heads',4));width=max(1,self.hidden//heads)
        self.layers=nn.ModuleList([SimpleHGNLayer(self.hidden,width,heads,r+1,self.dropout),SimpleHGNLayer(width*heads,width,heads,r+1,self.dropout,residual=True),SimpleHGNLayer(width*heads,self.c,1,r+1,self.dropout,residual=True,activation=False)])
        self.implementation_notes.append({'heterogeneous_input':'original typed graph with type-specific projections and edge-type embeddings','target_type':target,'total_nodes':offset,'typed_edges_including_self':self.edges.shape[1],'featureless_types':'learnable identity embedding, no dense identity matrix'})
        # Non-target features were normalized into new tensors and all typed
        # edge arrays were cloned. Do not retain the raw torch.load mapping.
        raw=None;value=None;gc.collect()
    def forward(self,x,edge_index,aux=None):
        hs=[]
        for layer,feat in zip(self.projections,self.features):hs.append(layer.weight if isinstance(layer,nn.Embedding) else layer(feat))
        h=torch.cat(hs);att=None
        for layer in self.layers[:-1]:h,att=layer(h,self.edges,self.etypes,att);h=h.flatten(1)
        self.last_embedding=h[self.target_start:self.target_start+self.target_count]
        logits,_=self.layers[-1](h,self.edges,self.etypes);logits=F.normalize(logits.mean(1),dim=1)
        return logits[self.target_start:self.target_start+self.target_count]


MODEL_CLASSES={'MLP':MLP,'GCN':GCN,'GAT':GAT,'MixHop':MixHop,'GCNII':GCNII,'H2GCN':H2GCN,'GPR-GNN':GPRGNN,'LINKX':LINKX,'ACM-GCN':ACMGCN,'GGCN':GGCN,'GloGNN':GloGNN,'Dir-GNN':DirGNN,'ChebNetII':ChebNetII,'LSGNN':LSGNN,'GPFN':GPFN,'SGFormer':SGFormer,'Polynormer':Polynormer,'GRACE':GRACE,'PolyGCL':PolyGCL,'HAN':HAN,'Simple-HGN':SimpleHGN}


def make_baseline(name,bundle,config=None):
    if name not in MODEL_CLASSES:raise KeyError('Unimplemented baseline: '+name)
    t=time.perf_counter();model=MODEL_CLASSES[name](bundle,config or {});model.prepare();model.precompute_s=time.perf_counter()-t
    return model
