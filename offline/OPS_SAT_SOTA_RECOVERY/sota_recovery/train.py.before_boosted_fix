import argparse
import json
import random
import time
import copy
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import dump,load
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import ExtraTreesClassifier,HistGradientBoostingClassifier,RandomForestClassifier
from .features import make_dataset,load_prepared,digest
from .models import FusionNet,FusionTransformer,TabularMLP,SegmentDataset
from .evaluate import choose_threshold,evaluate

CANDIDATES=['extratrees','histgb','catboost','lightgbm','xgboost','tabpfn','fcnn18','mlp','fusion','fusion_transformer']

def seed_all(seed):
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def create_tabular(model,seed,device):
    if model=='extratrees':
        return ExtraTreesClassifier(n_estimators=650,max_features=.85,min_samples_leaf=1,
            class_weight='balanced_subsample',n_jobs=4,random_state=seed)
    if model=='histgb':
        return HistGradientBoostingClassifier(max_iter=450,max_leaf_nodes=15,learning_rate=.035,
            l2_regularization=5,min_samples_leaf=14,random_state=seed)
    if model=='catboost':
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=1600,depth=5,learning_rate=.035,l2_leaf_reg=5,
            loss_function='Logloss',eval_metric='AUC',random_seed=seed,verbose=False,
            task_type='GPU' if device=='cuda' else 'CPU',thread_count=4,allow_writing_files=False)
    if model=='lightgbm':
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=950,num_leaves=15,max_depth=-1,learning_rate=.035,
            min_child_samples=15,subsample=.9,colsample_bytree=.9,reg_lambda=5,
            random_state=seed,verbosity=-1,n_jobs=4)
    if model=='tabpfn':
        from tabpfn import TabPFNClassifier
        return TabPFNClassifier()
    if model=='xgboost':
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=1000,max_depth=4,learning_rate=.032,
            min_child_weight=3,colsample_bytree=.85,subsample=.85,reg_lambda=4,
            objective='binary:logistic',eval_metric='aucpr',tree_method='hist',n_jobs=4,
            random_state=seed)
    raise ValueError(model)

def train_tabular(model,X_train,y_train,X_val,y_val,seed,device):
    m=create_tabular(model,seed,device)
    # Keep fit calls compatible with several installed CatBoost/LightGBM/XGBoost versions
    if model=='catboost':
        m.fit(X_train,y_train,eval_set=(X_val,y_val),early_stopping_rounds=125,verbose=False)
    elif model=='lightgbm':
        import lightgbm as lgb
        m.fit(X_train,y_train,eval_set=[(X_val,y_val)],callbacks=[lgb.early_stopping(90,verbose=False)])
    elif model=='tabpfn':
        from tabpfn import TabPFNClassifier
        return TabPFNClassifier()
    if model=='xgboost':
        try:
            m.set_params(early_stopping_rounds=110)
            m.fit(X_train,y_train,eval_set=[(X_val,y_val)],verbose=False)
        except (TypeError,ValueError):
            m.set_params(early_stopping_rounds=None)
            m.fit(X_train,y_train)
    else:
        m.fit(X_train,y_train)
    return m

def create_net(name,n_tab):
    if name=='fusion':return FusionNet(n_tab)
    if name=='fusion_transformer':return FusionTransformer(n_tab)
    if name in ('mlp','fcnn18'):return TabularMLP(n_tab)
    raise ValueError(name)

def net_probs(model,table,wave,channels,device,batch=256):
    import torch
    model.eval();arr=[]
    with torch.no_grad():
        for a in range(0,len(table),batch):
            sl=slice(a,a+batch)
            logits=model(torch.from_numpy(table[sl]).to(device),
                         torch.from_numpy(wave[sl]).to(device),
                         torch.from_numpy(channels[sl].astype(np.int64)).to(device))
            arr.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(arr)

def train_neural(name, Xtr,Xv,Wtr,Wv,Ctr,Cv,ytr,yv,seed,device,epochs,batch,save):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    seed_all(seed)
    model=create_net(name,Xtr.shape[1]).to(device)
    ds=SegmentDataset(Xtr,Wtr,Ctr,ytr)
    dl=DataLoader(ds,batch_size=batch,shuffle=True,num_workers=0,drop_last=False)
    weights=torch.tensor([min(4.,max(1.,len(ytr[ytr==0])/max(1,len(ytr[ytr==1]))))],dtype=torch.float32,device=device)
    loss_fn=nn.BCEWithLogitsLoss(pos_weight=weights)
    optim=torch.optim.AdamW(model.parameters(),lr=7e-4,weight_decay=1e-3)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=epochs,eta_min=1e-5)
    best=-float('inf');state=None;patience=0;hist=[]
    for epoch in range(1,epochs+1):
        model.train();ls=[]
        for tab,wav,ch,lab in dl:
            tab=tab.to(device);wav=wav.to(device);ch=ch.to(device);lab=lab.to(device)
            optim.zero_grad(set_to_none=True)
            logits=model(tab,wav,ch)
            loss=loss_fn(logits,lab)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.5)
            optim.step();ls.append(float(loss.item()))
        scheduler.step()
        pr=net_probs(model,Xv,Wv,Cv,device)
        from sklearn.metrics import average_precision_score
        ap=float(average_precision_score(yv,pr))
        hist.append({'epoch':epoch,'train_loss':float(np.mean(ls)),'validation_ap':ap})
        if ap>best+1e-5:
            best=ap;state=copy.deepcopy(model.state_dict());patience=0
        else:patience+=1
        if epoch==1 or epoch%10==0: print(f'  {name} epoch {epoch}: train={np.mean(ls):.4f} val_AP={ap:.4f}',flush=True)
        if patience>=18:break
    if state is None:raise RuntimeError('Neural training failed to save best model')
    model.load_state_dict(state)
    torch.save({'name':name,'state_dict':state,'n_tab':Xtr.shape[1],'seed':seed,
                'epochs_trained':len(hist),'val_ap_best':best},save)
    return model,hist

def main(argv=None):
    ap=argparse.ArgumentParser(description='OPS-SAT supervised SOTA recovery, development-only until --mode finalize')
    ap.add_argument('--data-dir',type=Path,default=Path('opssat_study/data'))
    ap.add_argument('--out',type=Path,default=Path('opssat_study/results/sota_supervised_v1'))
    ap.add_argument('--mode',choices=['prepare','pilot','finalize'],default='pilot')
    ap.add_argument('--models',default='extratrees,histgb,catboost,lightgbm,xgboost,fcnn18,mlp,fusion,fusion_transformer')
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    ap.add_argument('--epochs',type=int,default=100)
    ap.add_argument('--batch-size',type=int,default=64)
    ap.add_argument('--max-train',type=int,default=0,help='Only for smoke tests')
    ap.add_argument('--force-reprepare',action='store_true')
    ap.add_argument('--force-retrain',action='store_true')
    args=ap.parse_args(argv)
    import torch
    device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable, choose --device cpu')
    args.out.mkdir(parents=True,exist_ok=True)
    prep=args.out/'prepared'
    if args.force_reprepare and (args.out/'models').exists():
        raise RuntimeError('Do not reprepare underneath existing checkpoints; use a fresh --out folder.')
    if args.force_reprepare or not (prep/'prepared_supervised.npz').exists():
        print('Generating leakage-controlled supervised segment inputs...',flush=True)
        make_dataset(args.data_dir,prep,seed=args.seed)
    spec=json.loads((prep/'feature_spec.json').read_text())
    if int(spec['seed']) != args.seed:
        raise ValueError('Cached prepared split uses a different seed. Use a NEW --out directory.')
    for nm,stored_hash in spec['source_sha256'].items():
        if digest(args.data_dir/nm)!=stored_hash:
            raise ValueError(f'Source file {nm} changed. Use a NEW --out directory; do not silently reuse cache.')
    p=load_prepared(prep)
    split=p['split'];yt=p['y'];X=p['Xtab'];W=p['Xwave'];Ch=p['channel_idx']
    tr=np.where(split=='train')[0];val=np.where(split=='val')[0];test=np.where(split=='test')[0]
    print('Partitions',len(tr),len(val),len(test),'features',X.shape,'waveforms',W.shape,'device',device,flush=True)
    if args.mode=='prepare':return
    # a transform fitted STRICTLY on development training rows, saved for reuse
    scalerfile=args.out/'tab_scaler.joblib'
    if scalerfile.exists():scaler=load(scalerfile)
    else:
        scaler=RobustScaler(quantile_range=(10,90)).fit(X[tr]);dump(scaler,scalerfile)
    norm=np.clip(np.nan_to_num(scaler.transform(X),nan=0,posinf=0,neginf=0),-15,15).astype('float32')
    # Trees use clipped original feature values, neural use robust-scaled features
    Xtree=np.clip(np.nan_to_num(X,nan=0,posinf=0,neginf=0),-1e7,1e7)
    models=[s.strip() for s in args.models.split(',') if s.strip()]
    if any(m not in CANDIDATES for m in models):raise ValueError('Invalid model name')
    if args.mode=='pilot':
        if args.max_train:
            rng=np.random.default_rng(args.seed)
            keep=min(len(tr),args.max_train)
            pick=[]
            for cls in [0,1]:
                ids=tr[yt[tr]==cls]
                share=round(keep*len(ids)/max(len(tr),1))
                pick.extend(rng.choice(ids,min(share,len(ids)),replace=False).tolist())
            tr=np.sort(np.unique(pick))
        rows=[]
        for name in models:
            print('\n===',name,'===',flush=True)
            dest=args.out/'models'/name;dest.mkdir(parents=True,exist_ok=True)
            t0=time.perf_counter()
            prior=dest/'validation_metrics.json'
            if prior.exists() and not args.force_retrain:
                previous=json.loads(prior.read_text())
                expected={'seed':args.seed,'max_train':args.max_train,'epochs':args.epochs}
                if previous.get('run_spec')!=expected:
                    raise ValueError('Run settings changed for '+name+'. Use NEW --out, or explicit --force-retrain.')
                print('REUSE completed model:',name,flush=True)
                rows.append(previous)
                continue
            try:
                if name in ('mlp','fusion','fusion_transformer','fcnn18'):
                    nt=norm[:,:18] if name=='fcnn18' else norm
                    m,hist=train_neural(name,nt[tr],nt[val],W[tr],W[val],Ch[tr],Ch[val],
                                        yt[tr],yt[val],args.seed,device,args.epochs,args.batch_size,dest/'model.pt')
                    prob=net_probs(m,nt[val],W[val],Ch[val],device)
                    (dest/'history.json').write_text(json.dumps(hist,indent=2))
                    parameters=sum(v.numel() for v in m.parameters())
                else:
                    try:
                        m=train_tabular(name,Xtree[tr],yt[tr],Xtree[val],yt[val],args.seed,device)
                    except Exception as e:
                        if name=='catboost' and device=='cuda':
                            print('CatBoost GPU backend failed; retry CatBoost CPU only:',str(e)[:180],flush=True)
                            m=train_tabular(name,Xtree[tr],yt[tr],Xtree[val],yt[val],args.seed,'cpu')
                        else: raise
                    prob=m.predict_proba(Xtree[val])[:,1]
                    dump(m,dest/'model.joblib');parameters=None
                if not np.isfinite(prob).all():raise RuntimeError('Nonfinite probabilities')
                threshold=choose_threshold(yt[val],prob)
                metrics=evaluate(yt[val],prob,threshold)
                metrics.update({'model':name,'train_seconds':round(time.perf_counter()-t0,2),
                                'parameter_count':parameters,'device':device,
                                'run_spec':{'seed':args.seed,'max_train':args.max_train,'epochs':args.epochs}})
                (dest/'validation_metrics.json').write_text(json.dumps(metrics,indent=2))
                (dest/'threshold.json').write_text(json.dumps({'threshold':threshold},indent=2))
                pd.DataFrame({'segment_id':p['segment_ids'][val],'y':yt[val],
                              'score':prob,'split':'val'}).to_csv(dest/'validation_predictions.csv',index=False)
                rows.append(metrics)
                print('VALIDATION',name,'F1',round(metrics['f1'],4),'PR-AUC',round(metrics['pr_auc'],4),
                      'Recall',round(metrics['recall'],4),flush=True)
            except ModuleNotFoundError as e:
                print('OPTIONAL DEPENDENCY MISSING',name,str(e),'(skip; no auto-install)',flush=True)
            except ImportError as e:
                print('OPTIONAL IMPORT FAILED',name,str(e),'(skip)',flush=True)
        existing=set(str(v['model']) for v in rows)
        for f in (args.out/'models').glob('*/validation_metrics.json'):
            if f.parent.name not in existing:
                rows.append(json.loads(f.read_text()))
        if not rows:raise RuntimeError('No models trained')
        pd.DataFrame(rows).sort_values(['f1','pr_auc'],ascending=False).to_csv(args.out/'validation_comparison.csv',index=False)
        print('WROTE',args.out/'validation_comparison.csv',flush=True)
    else:
        # One-shot test must use already validated, frozen pilot checkpoints.
        lockfile=args.out/'locked_selection.json'
        if not lockfile.exists():
            raise FileNotFoundError('First create locked_selection.json with lock_selection.py')
        lock=json.loads(lockfile.read_text())
        models=lock['models']
        outtest=args.out/'OFFICIAL_TEST_ONCE'
        if outtest.exists():
            raise FileExistsError(f'{outtest} already exists; refusing repeated official test evaluation')
        outtest.mkdir()
        probs=[]
        for name in models:
            folder=args.out/'models'/name
            if name in ('mlp','fusion','fusion_transformer','fcnn18'):
                item=torch.load(folder/'model.pt',map_location=device,weights_only=False)
                m=create_net(name,int(item['n_tab'])).to(device)
                m.load_state_dict(item['state_dict']);m.eval()
                nt=norm[:,:18] if name=='fcnn18' else norm
                pr=net_probs(m,nt[test],W[test],Ch[test],device)
            else:
                m=load(folder/'model.joblib')
                pr=m.predict_proba(Xtree[test])[:,1]
            probs.append(pr)
        ensemble=np.mean(probs,axis=0)
        threshold=float(lock['threshold'])
        result=evaluate(yt[test],ensemble,threshold)
        result['models']=models
        result['benchmark']='OPSSAT-AD v2 official split' if len(test)==529 and len(yt)==2123 else 'SYNTHETIC/UNVERIFIED DATA: not an official benchmark score'
        (outtest/'test_metrics.json').write_text(json.dumps(result,indent=2))
        pd.DataFrame({'segment_id':p['segment_ids'][test],'label':yt[test],
                      'score':ensemble,'predicted':(ensemble>=threshold).astype(int)}).to_csv(outtest/'test_predictions.csv',index=False)
        print('OFFICIAL ONE-SHOT TEST:',json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
