#!/usr/bin/env python3
"""OPS-SAT offline v4: 5-seed, 5-fold leak-aware ablations + nested fusion tuning.

NO OFFICIAL TEST EVALUATION OR ACCESS. All primary metrics from OFFICIAL TRAIN OOF.
Final selected model is refitted on all 1594 official train segments, UNTESTED.
"""
import argparse,csv,hashlib,json,os,statistics,sys,time
from pathlib import Path
import numpy as np
from v3_reference_core import (THETA,THETA_GRID,WIDTHS,HIST_CFG,DEFAULT_FAMILIES,
 classifier_metrics,neural_complexity,make_mlp,sha256,json_dump,write_csv,hist_structure,latency_cpu)
from data_cv import (load_training_only,make_folds,context,fit_channel_calibration,make_features)
from learn_cv import train_pair, _fit_nn, atomic_save

SEEDS=[42,43,44,45,46]
ALPHA_GRID=np.round(np.linspace(0,1,11),10).tolist()
# A, B and C predeclared, not test-selected.
THETA_SEARCH=sorted(set(THETA_GRID+[.25,.55,.65,.75]))

def specs():
    sets={'F18':list(range(18)),'F27':list(range(18))+list(range(101,110)),
          'F101':list(range(101)),'F110':list(range(110))}
    a=[]
    for id,cols in sets.items():a.append({'group':'A_features','id':id,'cols':cols,'depth':'D3','h':450})
    for d in ('D1','D2','D4'):
        a.append({'group':'B_depth','id':d,'cols':sets['F110'],'depth':d,'h':450})
    for i in (100,250,650):
        a.append({'group':'B_trees','id':f'H{i}','cols':sets['F110'],'depth':'D3','h':i})
    for family,cut in DEFAULT_FAMILIES.items():
        a.append({'group':'A_family','id':'DROP_'+family,'cols':[i for i in range(110) if i not in cut],'depth':'D3','h':450})
    assert len(a)==14
    return a

def config_id(c):return c['group']+'/'+c['id']

def fold_metrics(row,y,pm,ph,stats,fold,seed,eval_label):
    probs={'MLP':pm,'HistGB':ph,'MLP+HistGB':.5*(pm+ph)}
    out=[]
    for model,p in probs.items():
        m=classifier_metrics(y,p,THETA)
        mstats={k:v for k,v in stats.items() if k in ('mlp_parameters','mlp_dense_macs','mlp_dense_flops_lower_bound',
               'hist_trees','hist_nodes','hist_leaves','hist_max_depth','mlp_cpu_p50_ms',
               'hist_cpu_p50_ms','ensemble_cpu_p50_lower_ms','mlp_cv_best_epoch','mlp_train_seconds','hist_train_seconds')}
        if model=='HistGB':
            for key in ('mlp_parameters','mlp_dense_macs','mlp_dense_flops_lower_bound','mlp_cpu_p50_ms','mlp_cv_best_epoch'):
                mstats[key]=None
        elif model=='MLP':
            for key in ('hist_trees','hist_nodes','hist_leaves','hist_max_depth','hist_cpu_p50_ms'):
                mstats[key]=None
        if model!='MLP+HistGB':mstats['ensemble_cpu_p50_lower_ms']=None
        out.append({'group':row['group'],'configuration':row['id'],'model':model,'fold':fold,'seed':seed,
            'n_train':stats['n_train'],'n_validation':len(y),'evaluation':eval_label,
            'n_features':len(row['cols']),'depth':row['depth'],'requested_trees':row['h'],
            **m,**mstats})
    return out

def optimize(p_m,p_h,y):
    candidates=[]
    for a in ALPHA_GRID:
        p=a*p_m+(1-a)*p_h
        for theta in THETA_SEARCH:
            m=classifier_metrics(y,p,float(theta))
            # max F1, then PR-AUC (weight relevant), fewer FP, stable α/θ closeness
            key=(m['f1'],m['pr_auc'],-m['fp'],-abs(a-.5),-abs(theta-THETA))
            candidates.append((key,a,float(theta),m))
    best=max(candidates,key=lambda x:x[0])
    return {'alpha_mlp':float(best[1]),'theta':float(best[2]),
            'inner_oof_f1':best[3]['f1'],'inner_oof_pr_auc':best[3]['pr_auc'],
            'inner_oof_fp':best[3]['fp'],'searched_weights':len(ALPHA_GRID),
            'searched_thresholds':len(THETA_SEARCH)}

def make_oof(rows,folds,cfg,seed,source,work,device,epochs,batch,smoke,callback=None):
    pm=np.full(len(rows),np.nan);ph=np.full(len(rows),np.nan)
    for fold,(fi,vi) in enumerate(folds):
        p1,p2,stats=train_pair(rows,source['names'],source['provenance'],fi,vi,
             cfg['cols'],cfg['depth'],cfg['h'],seed,work,device,epochs,batch,smoke)
        if np.any(np.isfinite(pm[vi])):raise RuntimeError('A segment was scored in multiple validation folds')
        pm[vi]=p1;ph[vi]=p2
        if callback:callback(fold,fi,vi,p1,p2,stats)
    if not np.isfinite(pm).all() or not np.isfinite(ph).all():raise RuntimeError('Not all official training segments received OOF predictions')
    return pm,ph

def nested_fusion(rows,outer_folds,cfg,source,work,device,epochs,batch,smoke):
    """Model training/epoch selection on outer train only, meta tuning on its
    inner OOF only, reporting on disjoint outer fold. No refit on outer test.
    """
    all_rows=[];p_meta=np.full(len(rows),np.nan);p_fixed=np.full(len(rows),np.nan)
    for outer,(fit,held) in enumerate(outer_folds):
        inner_n=2 if smoke else 3
        inner_folds=make_folds(rows,fit,inner_n,30303+outer)
        pi=np.full(len(rows),np.nan);hi=np.full(len(rows),np.nan)
        for inn,(a,b) in enumerate(inner_folds):
            p,h,_=train_pair(rows,source['names'],source['provenance'],a,b,
                cfg['cols'],cfg['depth'],cfg['h'],42,work,device,epochs,batch,smoke)
            pi[b]=p;hi[b]=h
        assert np.isfinite(pi[fit]).all() and not np.isfinite(pi[held]).any()
        y_inner=np.asarray([rows[i]['y'] for i in fit])
        choice=optimize(pi[fit],hi[fit],y_inner)
        # Outer model: early-stopping pilot runs using SUBSPLIT inside fit;
        # no outer heldout labels enter calibration/training/selection.
        pm,ph,stats=train_pair(rows,source['names'],source['provenance'],fit,held,
           cfg['cols'],cfg['depth'],cfg['h'],42,work,device,epochs,batch,smoke)
        p=choice['alpha_mlp']*pm+(1-choice['alpha_mlp'])*ph
        y=np.asarray([rows[i]['y'] for i in held])
        metrics=classifier_metrics(y,p,choice['theta'])
        baseline=classifier_metrics(y,.5*(pm+ph),THETA)
        p_meta[held]=p
        p_fixed[held]=.5*(pm+ph)
        all_rows.append({'outer_fold':outer,'n_train':len(fit),'n_outer_holdout':len(held),
              **choice,**{'outer_'+k:v for k,v in metrics.items()},
              **{'baseline_'+k:v for k,v in baseline.items()}})
        print('NESTED outer',outer,'alpha',choice['alpha_mlp'],'theta',choice['theta'],
          'holdout F1',round(metrics['f1'],4),flush=True)
    write_csv(Path(work)/'table_D_nested_fusion_by_outer_fold.csv',all_rows)
    y=np.asarray([r['y'] for r in rows])
    # Different threshold per fold -> pooled binary predictions are aggregated
    # directly, not by applying a single threshold to all p_meta.
    counts={x:sum(int(r['outer_'+x]) for r in all_rows) for x in ('tp','fp','tn','fn')}
    tp,fp,fn=counts['tp'],counts['fp'],counts['fn']
    f1=2*tp/(2*tp+fp+fn);precision=tp/(tp+fp) if tp+fp else 0.;recall=tp/(tp+fn) if tp+fn else 0.
    original=classifier_metrics(y,p_fixed,THETA)
    summary={'n_outer_folds':len(outer_folds),'n_training_segments':len(rows),
      'nested_alpha_theta_outer_predictions':{'tp':tp,'fp':fp,'tn':counts['tn'],'fn':fn,
                            'precision':precision,'recall':recall,'f1':f1},
      'fixed_half_original_threshold_oof':original,
      'caution':'Nested outer-fold evaluation only for predeclared F110/D3/H450; outer-fold epochs selected from inner training subsplit. These are TRAIN-set OOF, not official-test performance.'}
    json_dump(Path(work)/'table_D_nested_fusion_summary.json',summary)
    return all_rows,summary

def group_summary(per_seed):
    out=[]
    ids=[]
    for r in per_seed:
        k=(r['group'],r['configuration'],r['model'])
        if k not in ids:ids.append(k)
    for group,conf,model in ids:
        ss=[r for r in per_seed if (r['group'],r['configuration'],r['model'])==(group,conf,model)]
        a={'group':group,'configuration':conf,'model':model,'n_seeds':len(ss),
           'n_oof':ss[0]['n_validation'],'n_features':ss[0]['n_features'],
           'depth':ss[0]['depth'],'requested_trees':ss[0]['requested_trees']}
        for field in ('precision','recall','f1','pr_auc','roc_auc','mcc','fp','fn','mlp_parameters','mlp_dense_macs','mlp_dense_flops_lower_bound',
               'hist_trees','hist_nodes','hist_leaves','hist_max_depth','mlp_cpu_p50_ms','hist_cpu_p50_ms','ensemble_cpu_p50_lower_ms','mlp_cv_best_epoch'):
            vals=[float(s[field]) for s in ss if s.get(field) is not None]
            a[field+'_mean']=np.mean(vals).item() if vals else None
            a[field+'_sd']=np.std(vals,ddof=1).item() if len(vals)>1 else (0. if vals else None)
        out.append(a)
    return out

def latex_summary(path,rows,caption):
    lines=['\\begin{table*}[t]','\\centering','\\caption{'+caption+'}','\\scriptsize',
      '\\begin{tabular}{@{}lrrrrrrr@{}}','\\toprule',
      'Variant & F1 (mean$\\pm$SD) & PR-AUC (mean$\\pm$SD) & MLP params & Dense MACs & Dense FLOPs & Trees & Nodes \\\\',
      '\\midrule']
    for r in rows:
        def num(k,fmt):return fmt % float(r[k+'_mean']) if r.get(k+'_mean') is not None else '--'
        f1=num('f1','%.4f')+'$\\pm$'+num('f1','%.4f').replace(num('f1','%.4f'),('%.4f'%r['f1_sd']))
        ap=num('pr_auc','%.4f')+'$\\pm$'+('%.4f'%r['pr_auc_sd'])
        lines.append(' & '.join([r['configuration'].replace('_',r'\_'),f1,ap,num('mlp_parameters','%.0f'),
                   num('mlp_dense_macs','%.0f'),num('mlp_dense_flops_lower_bound','%.0f'),
                   num('hist_trees','%.0f'),num('hist_nodes','%.0f')])+r' \\')
    lines+=['\\bottomrule','\\end{tabular}',r'\par {\scriptsize Five-seed, five-fold TRAIN-only out-of-fold values. Dense MACs/FLOPs exclude nonlinearities, normalization, preprocessing and tree traversal.}','\\end{table*}']
    Path(path).write_text('\n'.join(lines)+'\n')

def prepare_tables(rows,configs,out,seeds,nfolds,smoke):
    out=Path(out);n=len(rows);y=np.asarray([r['y'] for r in rows])
    rec=[];theta_by_seed=[];theta_pooled=[]
    for config in configs:
        for seed in seeds:
            f=out/'oof'/f"{config['group']}__{config['id']}__seed{seed}.npz"
            with np.load(f,allow_pickle=False) as z:pm=z['mlp'];ph=z['histgb']
            for typ,p in [('MLP',pm),('HistGB',ph),('MLP+HistGB',.5*(pm+ph))]:
                metric=classifier_metrics(y,p,THETA)
                fs=out/'per_fold_results.csv'
                # Complexity measured per-fold; mean these per fold, not per seed model load.
                sample=[r for r in csv.DictReader(fs.open()) if r['group']==config['group'] and r['configuration']==config['id'] and int(r['seed'])==seed and r['model']==typ]
                if len(sample)!=nfolds:raise ValueError('Expected one row per fold')
                stat={}
                for field in ('mlp_parameters','mlp_dense_macs','mlp_dense_flops_lower_bound','hist_trees','hist_nodes','hist_leaves','hist_max_depth',
                               'mlp_cpu_p50_ms','hist_cpu_p50_ms','ensemble_cpu_p50_lower_ms','mlp_cv_best_epoch'):
                    data=[float(r[field]) for r in sample if r.get(field) not in ('',None)]
                    stat[field]=float(np.mean(data)) if data else None
                rec.append({'group':config['group'],'configuration':config['id'],'seed':seed,'model':typ,
                  'evaluation':'SYNTHETIC_SMOKE' if smoke else 'official_train_1594_oof_never_official_test',
                  'n_validation':n,'n_features':len(config['cols']),'depth':config['depth'],
                  'requested_trees':config['h'],**metric,**stat})
                if config['id']=='F110' and config['group']=='A_features' and typ=='MLP+HistGB':
                    for theta in THETA_GRID:
                        theta_by_seed.append({'seed':seed,'source':'F110/D3/H450 OOF prediction',**classifier_metrics(y,p,theta)})
    write_csv(out/'per_seed_results.csv',rec)
    summary=group_summary(rec)
    write_csv(out/'all_configurations_summary.csv',summary)
    primary=[r for r in summary if r['model']=='MLP+HistGB']
    for filename,g in [('table_A_features','A_features'),('table_A_feature_family_summary','A_family'),
                       ('table_B_architecture_depth','B_depth'),('table_B_boosting_trees','B_trees')]:
        relevant=[r for r in primary if r['group']==g]
        if g=='B_depth':relevant=[next(r for r in primary if r['group']=='A_features' and r['configuration']=='F110')]+relevant
        if g=='B_trees':relevant=[next(r for r in primary if r['group']=='A_features' and r['configuration']=='F110')]+relevant
        if not relevant:continue
        write_csv(out/(filename+'.csv'),relevant)
        latex_summary(out/(filename+'.tex'),relevant,'OPS-SAT offline source-aligned '+g+' study, train-only cross-validated evidence.')
    write_csv(out/'table_C_theta_per_seed.csv',theta_by_seed)
    c=[]
    for theta in THETA_GRID:
        rr=[r for r in theta_by_seed if np.isclose(r['threshold'],theta,atol=1e-12)]
        entry={'threshold':theta,'n_seeds':len(rr),'source':'F110/D3/H450 OOF'}
        for k in ('precision','recall','f1','mcc','fp','fn','pr_auc','roc_auc'):
            values=np.asarray([r[k] for r in rr],float);entry[k+'_mean']=float(values.mean());entry[k+'_sd']=float(values.std(ddof=1)) if len(values)>1 else 0.
        c.append(entry)
    write_csv(out/'table_C_theta.csv',c)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7.5,4.5))
    for k in ('precision','recall','f1'):
        ax.plot([r['threshold'] for r in c],[r[k+'_mean'] for r in c],marker='o',label=k.capitalize())
    ax.axvline(THETA,linestyle=':',color='0.25',label='Original selected theta')
    ax.set(xlabel='Threshold theta',ylabel='Official-training OOF metric',ylim=(0,1.025));ax.grid(axis='y',alpha=.25)
    ax.legend(frameon=False);fig.tight_layout();fig.savefig(out/'figure_C_theta_oof.pdf');plt.close(fig)
    return summary,primary

def final_refit(rows,names,provenance,selected,rows_by_fold,work,device,epochs,batch,seeds):
    import torch,joblib
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.preprocessing import RobustScaler
    work=Path(work);full=work/'final_refit_unvalidated';full.mkdir(exist_ok=True)
    allix=np.arange(len(rows),dtype=int)
    cal=fit_channel_calibration(rows,allix)
    X=make_features(rows,allix,cal,names)
    y=np.asarray([r['y'] for r in rows],int)
    cols=selected['cols'];originals=[r for r in rows_by_fold if r['group']==selected['group'] and r['configuration']==selected['id'] and r['model']=='MLP+HistGB']
    if len(originals)!=len(seeds)*len(set(r['fold'] for r in originals)):
        raise ValueError('Missing crossvalidation epoch records')
    # Fixed training epoch count from internal early stop across all CV fits;
    # NO official test and no pseudo-'validation' drawn from official test.
    best_epochs=np.asarray([r['mlp_cv_best_epoch'] for r in originals],int)
    n_epochs=max(1,min(epochs,int(np.median(best_epochs))))
    scaler=RobustScaler(quantile_range=(10,90)).fit(X[:,cols])
    xm=np.clip(np.nan_to_num(scaler.transform(X[:,cols]),nan=0,posinf=0,neginf=0),-15,15).astype('float32')
    xh=np.clip(np.nan_to_num(X[:,cols],nan=0,posinf=0,neginf=0),-1e7,1e7)
    joblib.dump(scaler,full/'mlp_robust_scaler.joblib')
    json_dump(full/'channel_calibration_training_all_1594.json', {k:list(v) for k,v in cal.items()})
    json_dump(full/'feature_names_and_indices.json', {'feature_names':names,'selected_indices':cols,
       'selected_names':[names[i] for i in cols],'source_note':'All 1594 official training segments; original heldout test not accessed'})
    meta=[]
    for seed in seeds:
        mod=full/f'mlp_seed{seed}.pt'; hfile=full/f'histgb_seed{seed}.joblib';record=full/f'seed{seed}.json'
        if all(p.exists() for p in (mod,hfile,record)):
            rec=json.loads(record.read_text());
            if rec['selected_config']!=config_id(selected) or rec['fit_epochs']!=n_epochs:raise ValueError('Final existing model incompatible')
            meta.append(rec);continue
        t=time.perf_counter()
        mlp,_=_fit_nn(xm,y,device,WIDTHS[selected['depth']],seed,total_epochs=epochs,run_epochs=n_epochs,batch=batch)
        tm=time.perf_counter()-t
        hgb=HistGradientBoostingClassifier(**HIST_CFG,max_iter=selected['h'],random_state=seed)
        t=time.perf_counter();hgb.fit(xh,y);th=time.perf_counter()-t
        complexity=neural_complexity(mlp);tree=hist_structure(hgb)
        mlp.cpu();cpu_m=latency_cpu(mlp,xm,'torch',repeats=16,warmup=4);cpu_h=latency_cpu(hgb,xh,'hist',repeats=16,warmup=4)
        atomic_save({'state_dict':mlp.state_dict(),'n_features':len(cols),'widths':WIDTHS[selected['depth']],
            'feature_indices':cols,'seed':seed,'epochs':n_epochs,'test_evaluated':False},mod)
        joblib.dump(hgb,hfile,compress=3)
        rec=dict(seed=seed,selected_config=config_id(selected),n_train=len(y),fit_epochs=n_epochs,
         source='CV-selected candidate; no test has been evaluated',mlp_train_s=tm,hist_train_s=th,
         **complexity,**tree,mlp_cpu_p50_ms=cpu_m['cpu_p50_ms'],hist_cpu_p50_ms=cpu_h['cpu_p50_ms'],
         mlp_sha256=sha256(mod),hist_sha256=sha256(hfile))
        json_dump(record,rec);meta.append(rec)
        print('FULL FIT seed',seed,'n_train',len(y),'epochs',n_epochs,'(no test)',flush=True)
    base=meta[0]; nmodels=len(meta)
    aggregate_complexity={'five_seed_ensemble_mlp_parameters_total':int(nmodels*base['mlp_parameters']),
       'five_seed_ensemble_mlp_dense_macs_total':int(nmodels*base['mlp_dense_macs']),
       'five_seed_ensemble_mlp_dense_flops_lower_total':int(nmodels*base['mlp_dense_flops_lower_bound']),
       'five_seed_ensemble_hist_tree_nodes_total':sum(int(r['hist_nodes']) for r in meta),
       'five_seed_ensemble_hist_tree_count_total':sum(int(r['hist_trees']) for r in meta),
       'five_seed_ensemble_cpu_latency_lower_ms':sum(float(r['mlp_cpu_p50_ms'])+float(r['hist_cpu_p50_ms']) for r in meta),
       'complexity_convention':'All five independently refitted MLP and HistGB components, excluding feature extraction/aggregation and tree-branch FLOPs.'}
    json_dump(full/'final_refit_manifest.json',dict(status='CANDIDATE_UNTESTED',selected_configuration=selected,
        inference_composition='Average 5 MLP scores, average 5 HistGB scores, then alpha-weight two averages; no fifth-seed voting or threshold tuning on official test',
        aggregate_complexity=aggregate_complexity,
        threshold_from='training-only OOF calibrated selection',
        epoch_selection='median internal-stop epochs across five folds and five seeds',
        fit_epochs=n_epochs,training_segments=len(y),full_fit_seeds=seeds,models=meta,
        scientific_limitation='Not independently validated. No official test data was accessed by v4.'))
    return n_epochs
