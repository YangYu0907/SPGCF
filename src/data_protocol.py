"""Data access shared by SPGCF and the baselines. Read masks from prepared bundles."""
import os
from pathlib import Path

ROOT = PROJECT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'cache'
import gc,json,math,hashlib
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from cache_io import atomic_json,atomic_array,array_digest,file_hash,readonly_tensor,close_owners
DATASETS=['cora','chameleon','citeseer','squirrel','pubmed','actor','cornell','texas','roman_empire','minesweeper','physics','ogbn_arxiv','hin_acm','hin_dblp']
JL_SEED=20261201;JL_DIM=64

def mask_digest(masks):
    h=hashlib.sha256()
    for mask in masks:
        for key in ['train','val','test']:h.update(mask[key].numpy().tobytes())
    return h.hexdigest()

def _fixed_masks(name, bundle, label_access):
    if name == "ogbn_arxiv":
        columns, description = [0] * 5, "Official temporal split, repeated with five model seeds"
    else:
        columns = range(10)
        if name in ("physics", "hin_acm", "hin_dblp"):
            description = "Stratified partitions with seeds 28 through 37"
        elif name in ("roman_empire", "minesweeper"):
            description = "Official HeterophilousGraphDataset masks"
        else:
            description = "Bundled Pei/Geom-GCN split masks"
    return [{key: bundle[key + "_mask_pei"][:, s].bool().clone()
             for key in ("train", "val", "test")} for s in columns], description


def _features(name,raw,physics_dim,owners):
    raw=raw.float();original_dim=raw.shape[1];digest=array_digest(raw.numpy());use_sketch=name=='physics' and physics_dim and original_dim>physics_dim;dimension=int(physics_dim) if use_sketch else original_dim
    path=CACHE/'features'/f'{name}_D{dimension}_{digest[:20]}.npy';marker=path.with_suffix('.json')
    if not path.exists() or not marker.exists():
        shape=(raw.shape[0],dimension)
        if use_sketch:
            generator=torch.Generator().manual_seed(20261201);projection=torch.randn(original_dim,dimension,generator=generator)/math.sqrt(dimension)
            def fill(out):
                for start in range(0,len(raw),1024):out[start:start+1024]=F.normalize(F.normalize(raw[start:start+1024],dim=1)@projection,dim=1).numpy()
            info=atomic_array(path,shape,fill);del projection
        else:
            def fill(out):
                for start in range(0,len(raw),1024):out[start:start+1024]=F.normalize(raw[start:start+1024],dim=1).numpy()
            info=atomic_array(path,shape,fill)
        atomic_json(marker,{'schema':'features','source_feature_sha256':digest,'array':info})
    x=readonly_tensor(path,owners)
    protocol=(f'row-L2 then fixed Gaussian sketch {original_dim}->{physics_dim}, seed 20261201, row-L2' if use_sketch else 'row-L2 normalization; no feature compression')
    return x,protocol,str(path)

def load_dataset(name,physics_dim=256,label_access='all',split=0):
    if label_access not in ['all','train_val']:raise ValueError('label_access must be all or train_val')
    path=ROOT/'data/processed'/f'{name}.pt';b=torch.load(path,weights_only=True,mmap=True);masks,split_protocol=_fixed_masks(name,b,label_access)
    if not 0<=split<len(masks):raise IndexError('Invalid selected split')
    raw_y=b['y'].long().reshape(-1);n=b['x'].shape[0]
    for m in masks:
        if any(bool((m[a]&m[c]).any()) for a,c in [('train','val'),('train','test'),('val','test')]):raise ValueError('Overlapping masks')
        if not all(bool(v.any()) for v in m.values()):raise ValueError('Empty split partition')
    visible=masks[split]['train']|masks[split]['val'];train_labels=raw_y[masks[split]['train']].clone()
    if not len(train_labels) or bool((train_labels<0).any()):raise ValueError('Training labels must be known')
    classes=torch.unique(train_labels).sort().values;num_classes=int(classes.max())+1
    # WebKB Texas has a published vocabulary of five classes. Some training
    # masks lack a class. Use the vocabulary without consulting held-out labels.
    if name=='texas':
        num_classes=5
        if bool((train_labels>=num_classes).any()): raise ValueError('Class outside Texas vocabulary')
    elif not torch.equal(classes,torch.arange(num_classes)):
        raise ValueError('Train labels lack contiguous class IDs')
    if label_access=='train_val':y=torch.full((n,),-1,dtype=torch.long);y[visible]=raw_y[visible]
    else:y=raw_y.clone()
    owners=[];x,feature_protocol,feature_cache=_features(name,b['x'],physics_dim,owners)
    # Small integer edge arrays must not retain the entire torch.load mmap of a
    # large raw-feature archive (notably Physics) after features migrate to NPY.
    ei=b['edge_index'].long().clone();relations={k:v.long().clone() for k,v in b.get('relations',{}).items()};a=binary_adjacency(ei,n);directed=(a!=a.T).nnz>0
    metadata={'protocol_version':'transductive','dataset':name,'n_nodes':n,'n_features_original':b['x'].shape[1],'n_features_used':x.shape[1],'n_edges_stored':ei.shape[1],'n_classes':num_classes,'class_ids_from_train':classes.tolist(),'class_count_source':f'training labels of split{split}','label_access':label_access,'selected_split':split,'unknown_labels':int((y<0).sum()) if label_access=='all' else None,'masked_label_count':int((~visible).sum()) if label_access=='train_val' else 0,'directed':bool(directed),'edge_homophily':None,'homophily_note':'Full-graph label homophily not computed','split_protocol':split_protocol,'feature_protocol':feature_protocol,'feature_cache':feature_cache,'split_sha256':mask_digest(masks),'source_bundle':str(path),'source_size_bytes':path.stat().st_size,'split_sizes':[{k:int(v.sum()) for k,v in m.items()} for m in masks],'excluded_from_supervised_masks':[int((~(m['train']|m['val']|m['test'])).sum()) for m in masks],'relations':{k:v.shape[1] for k,v in relations.items()},'relation_note':'DBLP APTPA was top-25 truncated by existing preprocessing; APVPA full; ACM PSP full' if relations else None,'metric':'roc_auc' if name=='minesweeper' else 'accuracy'}
    atomic_json(PROJECT/'results/dataset_protocols'/f'{name}_{label_access}_split{split}.json',metadata);del raw_y,b;gc.collect()
    return {'name':name,'x':x,'y':y,'edge_index':ei,'relations':relations,'masks':masks,'metric':metadata['metric'],'metadata':metadata,'num_classes':num_classes,'_feature_maps':owners}

def binary_adjacency(edge_index,n):
    ei=edge_index.detach().cpu().numpy();a=sp.csr_matrix((np.ones(ei.shape[1],np.float32),(ei[0],ei[1])),shape=(n,n));a.data[:]=1;a.setdiag(0);a.eliminate_zeros();a.sort_indices();return a

def operator_dictionary(data):
    """Only x.shape/edge_index are read; labels and masks are irrelevant."""
    n=data['x'].shape[0];a=binary_adjacency(data['edge_index'],n);u=a.maximum(a.T).tocsr();u.setdiag(0);u.eliminate_zeros();inv=sp.diags(np.maximum(np.asarray(u.sum(1)).ravel(),1)**-.5);sym=(inv@u@inv).tocsr().astype(np.float32)
    dr=np.maximum(np.asarray(a.sum(1)).ravel(),1);dc=np.maximum(np.asarray(a.sum(0)).ravel(),1);out=(sp.diags(dr**-.5)@a@sp.diags(dc**-.5)).tocsr().astype(np.float32);ident=sp.eye(n,format='csr',dtype=np.float32)
    return {'sym':sym,'low':((ident+sym)*.5).tocsr(),'high':((ident-sym)*.5).tocsr(),'out':out,'in':out.T.tocsr()}

def sparse_operators(data):
    ops=operator_dictionary(data);return [ops[k] for k in ['sym','high','out','in']],[1.,1.,1.,1.]

def release_dataset(data):
    owners=data.pop('_feature_maps',[]);data.clear();close_owners(owners)
