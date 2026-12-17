def optimizer_for(method,model,cfg,stage='supervised'):
    import torch
    recipe=cfg.get('optimizer_recipe');lr=cfg['lr'];wd=cfg['weight_decay']
    if recipe=='adamw':return torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=wd)
    if stage=='unsupervised' and recipe=='polygcl_groups':
        m=model.core;groups=[{'params':m.encoder.lin1.parameters(),'lr':cfg['encoder_lr'],'weight_decay':cfg['encoder_wd']},{'params':m.disc.parameters(),'lr':cfg['encoder_lr'],'weight_decay':cfg['encoder_wd']},{'params':m.encoder.prop1.parameters(),'lr':cfg['prop_lr'],'weight_decay':cfg['prop_wd']},{'params':[m.alpha,m.beta],'lr':cfg['prop_lr'],'weight_decay':cfg['prop_wd']}]
        # Parameter iterators are consumed once by Adam. PReLU/BN parameters are
        # absent from the author's optimizer and remain unchanged here as well.
        return torch.optim.Adam(groups,lr=lr)
    if stage=='unsupervised':return torch.optim.Adam(model.core.parameters(),lr=lr,weight_decay=wd)
    if stage=='probe':return torch.optim.Adam(model.classifier.parameters(),lr=cfg.get('probe_lr',lr),weight_decay=cfg.get('probe_wd',wd))
    if recipe=='gpr_groups':groups=[{'params':list(model.lin1.parameters())+list(model.lin2.parameters()),'weight_decay':wd},{'params':[model.coeff],'weight_decay':0.}]
    elif recipe=='cheb_groups':groups=[{'params':list(model.lin1.parameters())+list(model.lin2.parameters()),'weight_decay':wd,'lr':lr},{'params':[model.temp],'weight_decay':cfg['prop_wd'],'lr':cfg['prop_lr']}]
    elif recipe=='gcnii_groups':groups=[{'params':model.convs.parameters(),'weight_decay':cfg['convolution_wd']},{'params':list(model.lin1.parameters())+list(model.lin2.parameters()),'weight_decay':wd}]
    elif recipe=='sgformer_groups':groups=[{'params':model.core.params1,'weight_decay':cfg['transformer_wd']},{'params':model.core.params2,'weight_decay':wd}]
    else:return torch.optim.Adam(model.parameters(),lr=lr,weight_decay=wd)
    return torch.optim.Adam(groups,lr=lr)
