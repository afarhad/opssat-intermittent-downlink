"""Source-aligned PyTorch MLP and HistGB training with untouched outer held-out folds.
Original hidden blocks, cosine scheduler, clipping, BCE weighting and RNG semantics.
"""
from pathlib import Path
import hashlib,json,os,time
import numpy as np
from v3_reference_core import (WIDTHS,HIST_CFG,fix_seed,make_mlp,neural_complexity,
                               hist_structure,latency_cpu,preprocessing,sha256,json_dump)
from data_cv import context,inner_stop_split,sha_index


def atomic_npz(path,**kw):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.stem+'.partial.npz');np.savez_compressed(tmp,**kw);os.replace(tmp,path)

def atomic_save(obj,path):
    import torch
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.partial');torch.save(obj,tmp);os.replace(tmp,path)

def prepared_matrices(fit,val,cols):
    return preprocessing(fit,val,cols)

def _fit_nn(xfit,yfit, device, widths, seed, total_epochs=100,stop_x=None,stop_y=None,run_epochs=None, batch=64):
    import torch
    from sklearn.metrics import average_precision_score
    fix_seed(seed)
    model=make_mlp(xfit.shape[1],widths).to(device)
    ds=torch.utils.data.TensorDataset(torch.from_numpy(np.asarray(xfit,np.float32)),torch.from_numpy(np.asarray(yfit,np.float32)))
    dl=torch.utils.data.DataLoader(ds,batch_size=batch,shuffle=True,num_workers=0,drop_last=False)
    npos=int(np.sum(yfit));nneg=len(yfit)-npos
    if not 0<npos<len(yfit):raise ValueError('Insufficient classes to train MLP')
    criterion=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([min(4.,max(1.,nneg/max(1,npos)))],dtype=torch.float32,device=device))
    optim=torch.optim.AdamW(model.parameters(),lr=7e-4,weight_decay=1e-3)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=total_epochs,eta_min=1e-5)
    best=-float('inf');best_ep=1;bad=0;hist=[]
    n_epoch=total_epochs if stop_x is not None else int(run_epochs)
    if n_epoch<=0 or n_epoch>total_epochs:raise ValueError('Bad epoch budget')
    for epoch in range(1,n_epoch+1):
        model.train();losses=[]
        for bx,by in dl:
            bx=bx.to(device);by=by.to(device)
            optim.zero_grad(set_to_none=True);logits=model(bx).reshape(-1)
            loss=criterion(logits,by);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.5)
            optim.step();losses.append(float(loss.item()))
        sched.step()
        entry={'epoch':epoch,'training_loss':float(np.mean(losses))}
        if stop_x is not None:
            model.eval();arr=[]
            with torch.no_grad():
                for j in range(0,len(stop_x),256):
                    x=torch.from_numpy(np.asarray(stop_x[j:j+256],np.float32)).to(device)
                    arr.append(torch.sigmoid(model(x).reshape(-1)).cpu().numpy())
            p=np.concatenate(arr)
            ap=float(average_precision_score(stop_y,p))
            entry['stop_ap']=ap
            if ap>best+1e-5:best=ap;best_ep=epoch;bad=0
            else:bad+=1
            hist.append(entry)
            if bad>=18:break
        else:hist.append(entry)
    model.eval()
    return model,{'best_epoch':int(best_ep) if stop_x is not None else int(n_epoch),
                  'best_stop_ap':float(best) if stop_x is not None else None,
                  'epochs_completed':len(hist),'history':hist}

def _predict_nn(model,x,device):
    import torch
    model.eval();vals=[]
    with torch.inference_mode():
        for j in range(0,len(x),256):
            a=torch.as_tensor(np.asarray(x[j:j+256],np.float32),device=device)
            vals.append(torch.sigmoid(model(a).reshape(-1)).cpu().numpy())
    return np.concatenate(vals).astype(float)

def train_pair(rows,names,provenance,train_indices,val_indices,cols,depth,h_iter,seed,
               work,device,epochs=100,batch=64,smoke=False):
    """Returns true out-of-fold predictions. Outer heldout labels NEVER influence
    feature calibration, scaling, training, checkpoint epochs or hyperparameter choice.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    import torch,joblib
    work=Path(work); f=np.asarray(train_indices,int);v=np.asarray(val_indices,int)
    feat_key='-'.join(map(str,cols)); fingerprint=hashlib.sha256((sha_index(f)+sha_index(v)+feat_key+depth+str(h_iter)+str(seed)+provenance['segments_csv_sha256']+provenance['dataset_csv_sha256']+provenance['raw_v5_source_sha256']+str(epochs)+str(batch)).encode()).hexdigest()
    task=fingerprint[:24];folder=work/'models'; folder.mkdir(parents=True,exist_ok=True)
    saved=folder/(task+'.npz');model_path=folder/(task+'.pt'); histpath=folder/(task+'.joblib'); metapath=folder/(task+'.json')
    if all(p.exists() for p in (saved,model_path,histpath,metapath)):
        stats=json.loads(metapath.read_text())
        if stats['fingerprint']!=fingerprint:raise ValueError('Cached model/labels inconsistent')
        with np.load(saved,allow_pickle=False) as z:
            if not np.array_equal(z['eval_indices'],v):raise ValueError('Cached validation indices mismatch')
            return z['p_mlp'],z['p_hist'],stats
    xfit,xval=context(rows,names,f,v,work/'features',provenance)
    mt,mv,ht,hv,scaler=prepared_matrices(xfit,xval,cols)
    yt=np.asarray([rows[i]['y'] for i in f],int)
    # This inner split is entirely inside the OUTER fit fold.
    stop_split=inner_stop_split(rows,f,seed+10937)
    t0=time.perf_counter()
    if stop_split is None:
        best_epoch=min(20,epochs)
        pilot_stats={'best_stop_ap':None,'epochs_completed':0}
    else:
        subfit,stop=stop_split
        sx,sv=context(rows,names,subfit,stop,work/'features',provenance)
        sm,svm,_,_,_=prepared_matrices(sx,sv,cols)
        sy=np.asarray([rows[i]['y'] for i in subfit],int)
        vy=np.asarray([rows[i]['y'] for i in stop],int)
        pilot,pilot_stats=_fit_nn(sm,sy,device,WIDTHS[depth],seed,total_epochs=epochs,stop_x=svm,stop_y=vy,batch=batch)
        best_epoch=int(pilot_stats['best_epoch'])
        del pilot
    fit,tinfo=_fit_nn(mt,yt,device,WIDTHS[depth],seed,total_epochs=epochs,run_epochs=best_epoch,batch=batch)
    p_m=_predict_nn(fit,mv,device)
    elapsed=float(time.perf_counter()-t0)
    # Never load outer validation y in any fit/pilot/eval-hyperparameter path.
    hgb=HistGradientBoostingClassifier(**HIST_CFG,max_iter=h_iter,random_state=seed)
    t1=time.perf_counter();hgb.fit(ht,yt);h_time=float(time.perf_counter()-t1)
    p_h=hgb.predict_proba(hv)[:,1]
    np_sc=neural_complexity(fit);nht=hist_structure(hgb)
    fit.cpu()
    lat_m=latency_cpu(fit,mv,'torch',repeats=12,warmup=3)
    lat_h=latency_cpu(hgb,hv,'hist',repeats=12,warmup=3)
    stats=dict(fingerprint=fingerprint,seed=int(seed),n_train=len(f),n_validation=len(v),feature_count=len(cols),
         feature_indices=list(cols),depth=depth,widths=WIDTHS[depth],hist_requested_iterations=h_iter,
         mlp_cv_best_epoch=best_epoch,mlp_internal_stop_ap=pilot_stats['best_stop_ap'],
         mlp_pilot_epochs=pilot_stats['epochs_completed'],mlp_refit_epochs=best_epoch,
         mlp_train_seconds=elapsed,hist_train_seconds=h_time,
         **np_sc,**nht,mlp_cpu_p50_ms=lat_m['cpu_p50_ms'],hist_cpu_p50_ms=lat_h['cpu_p50_ms'],
         ensemble_cpu_p50_lower_ms=lat_m['cpu_p50_ms']+lat_h['cpu_p50_ms'],
         hist_parameters=None,hist_dense_macs=None,hist_dense_flops=None,
         complexity_note='MLP dense operations only; tree compares/branches reported by nodes/depth and latency',
         fold_local_nominal_calibration=True,early_stopping_never_uses_outer_validation=True,
         epoch_selection='fixed_min_20_cap_no_independent_stop_group' if stop_split is None else 'grouped_internal_early_stop')
    joblib.dump({'model':hgb,'scaler':scaler,'feature_indices':list(cols),'fingerprint':fingerprint},histpath,compress=3)
    atomic_save({'state_dict':fit.state_dict(),'seed':int(seed),'widths':WIDTHS[depth],
                 'n_features':len(cols),'fit_epochs':best_epoch,'feature_indices':list(cols),
                 'source_training':'original-matched AdamW cosine clip 1.5 / seed order',
                 'fingerprint':fingerprint},model_path)
    atomic_npz(saved,p_mlp=p_m,p_hist=p_h,eval_indices=v)
    json_dump(metapath,stats)
    return p_m,p_h,stats
