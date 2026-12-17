"""Sequential, restartable baseline experiments. Run only when CPU queue is free.

All validation choices precede the one final test evaluation. Input features and
splits are exactly those returned by the shared data_protocol module.
"""
import os
from pathlib import Path
ROOT=PROJECT=Path(__file__).resolve().parents[1]
import argparse,copy,gc,hashlib,json,random,threading,time,traceback,ctypes
import numpy as np
import torch
torch.set_num_threads(8)
import torch.nn.functional as F
from sklearn.metrics import accuracy_score,roc_auc_score
from baseline_models import make_baseline,MODEL_CLASSES,SOURCES,adjacency,sparse_tensor
from data_protocol import load_dataset,DATASETS,atomic_json
from baseline_recipes import optimizer_for


HOMOGENEOUS_METHODS=[k for k in MODEL_CLASSES if k not in ['HAN','Simple-HGN']]
HIN_METHODS=['MLP','GCN','GAT','LSGNN','HAN','Simple-HGN']
SOURCE_REPOS={'MixHop':'H2GCN','LSGNN':'LSGNN','GPFN':'GPFN','SGFormer':'SGFormer','Polynormer':'Polynormer','PolyGCL':'PolyGCL','GRACE':'GRACE','H2GCN':'H2GCN','GPR-GNN':'GPRGNN','LINKX':'LINKX','ACM-GCN':'ACMGCN','GGCN':'GloGNN','GloGNN':'GloGNN','Dir-GNN':'DirGNN','ChebNetII':'ChebNetII','GCNII':'GCNII','HAN':'HAN','Simple-HGN':'SimpleHGN'}
LOADED_SOURCE_HASHES={name:hashlib.sha256((PROJECT/'src'/name).read_bytes()).hexdigest() for name in ['baseline_models.py','run_baselines.py','data_protocol.py','baseline_recipes.py','bounded_contrastive.py']}


def set_seed(seed):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)


def process_rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss/2**20
    except ImportError:
        class PMC(ctypes.Structure):
            _fields_=[('cb',ctypes.c_ulong),('PageFaultCount',ctypes.c_ulong),('PeakWorkingSetSize',ctypes.c_size_t),('WorkingSetSize',ctypes.c_size_t),('QuotaPeakPagedPoolUsage',ctypes.c_size_t),('QuotaPagedPoolUsage',ctypes.c_size_t),('QuotaPeakNonPagedPoolUsage',ctypes.c_size_t),('QuotaNonPagedPoolUsage',ctypes.c_size_t),('PagefileUsage',ctypes.c_size_t),('PeakPagefileUsage',ctypes.c_size_t)]
        value=PMC();value.cb=ctypes.sizeof(value)
        ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(),ctypes.byref(value),value.cb)
        return value.WorkingSetSize/2**20


class PeakRSS:
    def __init__(self):self.peak=process_rss_mb();self.stop=threading.Event()
    def sample(self):
        while not self.stop.wait(.05):self.peak=max(self.peak,process_rss_mb())
    def __enter__(self):self.thread=threading.Thread(target=self.sample,daemon=True);self.thread.start();return self
    def __exit__(self,*args):self.peak=max(self.peak,process_rss_mb());self.stop.set();self.thread.join()


def score(logits,y,mask,metric):
    yy=y[mask].numpy();zz=logits[mask].detach()
    if metric=='roc_auc':return float(roc_auc_score(yy,zz.softmax(1)[:,1].numpy()))
    return float(accuracy_score(yy,zz.argmax(1).numpy()))


@torch.no_grad()
def dirichlet_energy(embedding,edge_index):
    """tr(H^T (I-S_loop_free) H)/N; diagnostic operator only."""
    a=sparse_tensor(adjacency(edge_index,embedding.shape[0],loops=False,symmetric=True,norm='sym'))
    h=embedding.double();a=a.double()
    return max(0.,float((h*(h-torch.sparse.mm(a,h))).sum()/len(h)))


def source_info(method):
    base={'modelsourcefile':str(PROJECT/'src/baseline_models.py'),'modelsourcefile_sha256':LOADED_SOURCE_HASHES['baseline_models.py'],'loaded_source_sha256':LOADED_SOURCE_HASHES}
    repo=SOURCE_REPOS.get(method)
    deps=json.loads((ROOT/'config/upstream.json').read_bytes())
    if repo in deps:
        return {**base,**deps[repo]}
    import torch_geometric
    return {**base,'repo':'https://github.com/pyg-team/pytorch_geometric','commit':None,'package_version':torch_geometric.__version__,'implementation':'paper-equation port with PyTorch/PyG native operations'}


def scientific_config(cfg):
    return {k:v for k,v in cfg.items() if k not in {'datasets','methods','splits','tag','fail_fast','artifact_root'}}


def bundle_fingerprint(data):
    if data['metadata'].get('input_sha256'):return data['metadata']['input_sha256']
    dig=hashlib.sha256()
    items=[(key,data[key]) for key in ['x','y','edge_index']]
    items.extend(('relation:'+str(key),value) for key,value in sorted(data.get('relations',{}).items()))
    for key,value in items:
        array=value.detach().cpu().contiguous().numpy();dig.update(key.encode());dig.update(str((array.shape,str(array.dtype))).encode());dig.update(memoryview(array).cast('B'))
    result=dig.hexdigest();data['metadata']['input_sha256']=result;return result


def run_one(method,data,split,cfg,output_dir):
    seed=20261201+split;set_seed(seed);x=data['x'];ei=data['edge_index'];y=data['y'];masks=data['masks'][split]
    history=[];train_times=[];begin=time.perf_counter()
    with PeakRSS() as memory:
        model=make_baseline(method,data,cfg)
        precompute=model.precompute_s;train_start=time.perf_counter();unsup_epochs=0;pretrain_best_epoch=None;pretrain_best_loss=None;probe_fits=[];probe_iterations=[];probe_search_s=0.;pretrain_s=0.;best_probe_C=None
        if model.unsupervised:
            # Equal total update budget: half unsupervised, half frozen probe.
            # No validation or test labels enter the representation objective.
            pretrain_budget=int(cfg.get('pretrain_epochs',max(1,cfg['epochs']//2)))
            opt=optimizer_for(method,model,cfg,'unsupervised');pretrain_state=None;pretrain_best=float('inf');pretrain_best_epoch=0
            for epoch in range(1,pretrain_budget+1):
                model.train();step=time.perf_counter();opt.zero_grad(set_to_none=True)
                loss=model.unsup_loss(x,ei)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite unsupervised loss')
                loss.backward();opt.step();train_times.append(time.perf_counter()-step);unsup_epochs=epoch
                if epoch==1 or epoch%cfg['eval_every']==0:history.append({'stage':'unsupervised','epoch':epoch,'loss':float(loss.detach())})
                if cfg.get('progress') and (epoch==1 or epoch%20==0):print(data['name'],method,'pretrain',epoch,'loss',float(loss.detach()),flush=True)
                if cfg.get('pretrain_selection')=='minimum_unsupervised_loss':
                    if float(loss.detach())<pretrain_best:
                        pretrain_best=float(loss.detach());pretrain_best_epoch=epoch;pretrain_state={k:t.detach().cpu().clone() for k,t in model.core.state_dict().items()}
                    if epoch-pretrain_best_epoch>=int(cfg.get('pretrain_patience',pretrain_budget)):break
            if pretrain_state is not None:model.core.load_state_dict(pretrain_state);pretrain_best_loss=pretrain_best
            else:pretrain_best_epoch=unsup_epochs
            pretrain_s=time.perf_counter()-train_start
            model.eval();model.freeze_embeddings(x,ei)
            for param in model.core.parameters():param.requires_grad_(False)
            opt=optimizer_for(method,model,cfg,'probe')
            sup_epochs=int(cfg.get('probe_epochs',cfg['epochs']-unsup_epochs))
        else:
            opt=optimizer_for(method,model,cfg);sup_epochs=cfg['epochs']
        best=-float('inf');best_epoch=0;best_state=None;best_global=None;last_epoch=0;best_optimizer_state=None
        if cfg.get('probe_algorithm')=='ovr_logistic':
            from sklearn.linear_model import LogisticRegression
            from sklearn.multiclass import OneVsRestClassifier
            with torch.no_grad():model(x,ei);features=model.last_embedding.detach().numpy()
            probe_start=time.perf_counter()
            for index,C in enumerate(2.**np.arange(-10,10),1):
                begin_fit=time.perf_counter();head=OneVsRestClassifier(LogisticRegression(solver='liblinear',C=float(C),max_iter=2000),n_jobs=1)
                head.fit(features[masks['train'].numpy()],y[masks['train']].numpy());probe_fits.append((time.perf_counter()-begin_fit)*1000)
                probe_iterations.append({'C':float(C),'class_solver_iterations':[int(np.max(m.n_iter_)) for m in head.estimators_]})
                weights=np.vstack([m.coef_[0] for m in head.estimators_]);bias=np.array([m.intercept_[0] for m in head.estimators_])
                if len(head.estimators_)==1:weights=np.vstack([np.zeros_like(weights),weights]);bias=np.r_[0.,bias]
                with torch.no_grad():
                    model.classifier.weight.copy_(torch.from_numpy(weights));model.classifier.bias.copy_(torch.from_numpy(bias));logits=model(x,ei);v=score(logits,y,masks['val'],data['metric'])
                history.append({'stage':'frozen_ovr_logistic','C':float(C),'val_score':v*100})
                if v>best:best=v;best_probe_C=float(C);best_epoch=index;best_state={k:t.detach().cpu().clone() for k,t in model.state_dict().items()}
            probe_search_s=time.perf_counter()-probe_start;sup_epochs=0
        for epoch in range(1,sup_epochs+1):
            if method=='Polynormer' and cfg.get('phase_restore_best') and epoch-1==int(cfg['local_epochs']) and best_state is not None:
                model.load_state_dict(best_state)
                if best_optimizer_state is not None:opt.load_state_dict(best_optimizer_state)
            if hasattr(model,'set_epoch'):model.set_epoch(epoch-1,sup_epochs)
            model.train();step=time.perf_counter();opt.zero_grad(set_to_none=True)
            logits=model(x,ei);loss=F.cross_entropy(logits[masks['train']],y[masks['train']])
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite supervised loss')
            loss.backward();opt.step();train_times.append(time.perf_counter()-step);last_epoch=epoch
            if epoch==1 or epoch%cfg['eval_every']==0 or epoch==sup_epochs:
                model.eval()
                with torch.no_grad():val_logits=model(x,ei);v=score(val_logits,y,masks['val'],data['metric'])
                history.append({'stage':'linear_probe' if model.unsupervised else 'supervised','epoch':epoch,'loss':float(loss.detach()),'val_score':v*100})
                if v>best:
                    best=v;best_epoch=epoch;best_state={k:t.detach().cpu().clone() for k,t in model.state_dict().items()};best_global=getattr(getattr(model,'core',None),'_global',None)
                    if method=='Polynormer' and cfg.get('phase_restore_best') and epoch<=int(cfg['local_epochs']):best_optimizer_state=copy.deepcopy(opt.state_dict())
                # Polynormer must enter its global phase before early stopping.
                minimum=max(cfg['min_epochs'],int(cfg.get('local_epochs',sup_epochs//2))+cfg['min_epochs']) if method=='Polynormer' else cfg['min_epochs']
                if epoch>=minimum and epoch-best_epoch>=cfg['patience']:break
        if best_state is None:raise RuntimeError('No validation checkpoint available')
        train_s=time.perf_counter()-train_start;model.load_state_dict(best_state)
        if best_global is not None:model.core._global=best_global
        model.eval()
        with torch.no_grad():
            logits=model(x,ei)
            if cfg.get('validation_only'):test=float('nan');acc=float('nan')
            else:test=score(logits,y,masks['test'],data['metric']);acc=score(logits,y,masks['test'],'accuracy')
            embedding=model.last_embedding.detach().clone()
            energy=dirichlet_energy(embedding,ei)
            # End-to-end inference includes the encoder for frozen-probe methods.
            frozen=getattr(model,'frozen_embedding',None)
            if model.unsupervised:model.frozen_embedding=None
            model(x,ei);model(x,ei);times=[]
            for _ in range(cfg['inference_repeats']):
                st=time.perf_counter();model(x,ei);times.append((time.perf_counter()-st)*1000)
            if model.unsupervised:model.frozen_embedding=frozen
        parameters=sum(p.numel() for p in model.parameters());param_bytes=sum(p.numel()*p.element_size() for p in model.parameters())
        rec={'method':method,'model':method,'dataset':data['name'],'protocol':data['metadata']['split_protocol'],'split':split,'seed':seed,'metric':data['metric'],'score_units':'percent','accuracy':acc*100,'val_score':best*100,'test_score':test*100,'test_metric_pct':test*100,'dirichlet_energy':energy,'dirichlet_definition':'tr(H^T (I-S_sym) H)/N on last embedding, normalized self-loop symmetric operator; no row normalization of H','params':parameters,'param_bytes':param_bytes,'model_size_mb':param_bytes/2**20,'train_s':train_s,'epoch_ms':1000*float(np.mean(train_times)),'inference_ms':float(np.median(times)),'inference_all_ms':times,'precompute_s':precompute,'epochs_run':last_epoch+unsup_epochs,'best_epoch':best_epoch,'selected_global_phase':best_global,'unsupervised_epochs':unsup_epochs,'training_scope':'unsupervised transductive representation + frozen supervised linear probe' if model.unsupervised else 'full-graph transductive forward; training labels only for cross entropy','implementation':source_info(method),'implementation_notes':model.implementation_notes,'config':cfg,'selection_rule':'maximum validation metric; earlier checkpoint wins ties; one test evaluation after selection','inference_scope':'full graph encoder plus classifier; static precomputation excluded and separately reported','split_sha256':data['metadata']['split_sha256'],'elapsed_s':time.perf_counter()-begin}
        rec.update({'epoch_ms':1000*float(np.median(train_times)),'epoch_ms_mean':1000*float(np.mean(train_times)),'epoch_ms_median':1000*float(np.median(train_times)),'epoch_all_ms':[1000*t for t in train_times],'epoch_statistic':'median','epoch_timing_scope':'optimizer update including forward and backward; validation excluded','modelsourcefile_sha256':LOADED_SOURCE_HASHES['baseline_models.py'],'input_sha256':bundle_fingerprint(data)})
        rec.update({'pretrain_best_epoch':pretrain_best_epoch,'pretrain_best_loss':pretrain_best_loss,'pretrain_s':pretrain_s,'probe_candidate_fit_ms':probe_fits,'probe_fit_s':sum(probe_fits)/1000,'probe_search_s':probe_search_s,'probe_iterations':probe_iterations,'probe_best_C':best_probe_C,'recipe_id':cfg.get('recipe_id','shared_supervised_v1'),'recipe_note':cfg.get('recipe_note'),'optimizer_recipe':cfg.get('optimizer_recipe','Adam'),'supervised_epochs_run':last_epoch,'optimizer_epochs':unsup_epochs+last_epoch,'train_plus_probe_s':train_s,'best_epoch_scope':'C-grid candidate index' if best_probe_C is not None else 'supervised optimizer epoch'})
        rec['dirichlet_definition']='tr(H^T (I-S_loop_free) H)/N on last embedding; loop-free symmetric normalized diagnostic operator; baseline training propagation unchanged; no row normalization of H'
        rec['embedding_width']=int(embedding.shape[1]);rec['energy_per_feature']=energy/embedding.shape[1]
        norm2=float(embedding.double().square().sum());rec['embedding_squared_frobenius']=norm2
        rec['dirichlet_energy_per_feature']=rec['energy_per_feature'];rec['dirichlet_rayleigh']=energy*embedding.shape[0]/max(norm2,1e-30);rec['energy_per_squared_frobenius']=energy/max(norm2,1e-30)
        if cfg.get('validation_only'):
            for key in ['test_score','test_metric_pct','accuracy']:rec[key]=None
            rec['evaluation_scope']='validation-only diagnostic; no test label evaluation'
        if split==0:
            art=(Path(cfg['artifact_root']) if cfg.get('artifact_root') else PROJECT/'artifacts'/'baselines')/method/data['name'];art.mkdir(parents=True,exist_ok=True)
            checkpoint=art/'split0_checkpoint.pt';torch.save({'state_dict':best_state,'config':cfg,'seed':seed,'split':split,'global_phase':best_global,'source':source_info(method)},checkpoint)
            np.savez_compressed(art/'split0_outputs.npz',embedding=embedding.numpy(),logits=logits.detach().numpy(),prediction=logits.argmax(1).numpy(),y=y.numpy(),train_mask=masks['train'].numpy(),val_mask=masks['val'].numpy(),test_mask=masks['test'].numpy())
            rec['artifacts']={'checkpoint':str(checkpoint),'outputs':str(art/'split0_outputs.npz')}
        rec['history']=history
    rec['peak_rss_mb']=memory.peak
    del model,best_state,embedding,logits,opt;gc.collect()
    return rec




def main():
    parser=argparse.ArgumentParser(description='Run one baseline under its recorded per-graph protocol.')
    parser.add_argument('--method',required=True)
    parser.add_argument('--graph',required=True,choices=DATASETS)
    parser.add_argument('--split',required=True,type=int)
    args=parser.parse_args()
    conf=json.loads((ROOT/'config/baselines.json').read_bytes())
    if args.graph not in conf.get(args.method,{}):
        parser.error('No recorded protocol for this method and graph. See config/baselines.json.')
    cfg=conf[args.method][args.graph].copy()
    cfg.update(progress=True,validation_only=False)
    folder=ROOT/'results'/'baselines'/args.method/args.graph
    path=folder/f'split{args.split:02d}.json'
    if path.exists(): raise FileExistsError(path)
    data=load_dataset(args.graph,split=args.split)
    if not 0<=args.split<len(data['masks']):parser.error('Split index outside dataset range.')
    folder.mkdir(parents=True,exist_ok=True)
    result=run_one(args.method,data,args.split,cfg,folder)
    atomic_json(path,result)
    print(path,result['test_metric_pct'])

if __name__=='__main__':main()
