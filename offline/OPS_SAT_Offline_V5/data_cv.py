"""OPS-SAT original-source feature builder with FIT-FOLD-ONLY nominal calibration.

Never uses official heldout test labels/features for fitting, optimization or evaluation.
"""
from pathlib import Path
from collections import defaultdict
import csv,hashlib,json,sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'original_source'))
from sota_recovery.features import CHANNELS,ORIG_FEATURES,waveform_and_features,digest


def sha_index(arr):
    a=np.asarray(sorted(map(int,arr)),dtype=np.int32)
    return hashlib.sha256(a.tobytes()).hexdigest()[:20]

def load_training_only(project, smoke=False):
    """Standalone CSV loader; official test labels and values are never parsed."""
    dataset=Path(project).expanduser().resolve()
    meta_path=dataset/'dataset.csv';raw_path=dataset/'segments.csv'
    rows=[]
    with meta_path.open(newline='') as fh:
        for r in csv.DictReader(fh):
            if r['train'].strip() not in ('1','1.0'):continue
            ch=r['channel'];seg=r['segment']
            if ch not in CHANNELS:raise ValueError('Unknown channel')
            y=int(r['anomaly'])
            if y not in (0,1):raise ValueError('Nonbinary training label')
            rows.append(dict(id=ch+'::'+seg,channel=ch,segment=seg,y=y,
                official=np.nan_to_num(np.array([float(r[k]) for k in ORIG_FEATURES],dtype=np.float32))))
    ids=[r['id'] for r in rows]
    if len(set(ids))!=len(ids):raise ValueError('Duplicate parent IDs')
    if not smoke and len(rows)!=1594:raise ValueError('Expected 1594 official training parents')
    lookup=set(ids);raws=defaultdict(list)
    with raw_path.open(newline='') as fh:
        for r in csv.DictReader(fh):
            if r['train'].strip() not in ('1','1.0'):continue
            key=r['channel']+'::'+r['segment']
            if key not in lookup:raise ValueError('Training raw/metadata mismatch')
            raws[key].append((r['timestamp'],float(r['value'])))
    if set(raws)!=lookup:raise ValueError('Missing raw parent')
    for row in rows:
        ts,vs=zip(*raws[row['id']]);t=np.asarray(pd.to_datetime(list(ts),utc=True,format='mixed').astype('int64'),float)/1e9
        v=np.asarray(vs,float);ix=np.argsort(t,kind='stable');t=t[ix];v=v[ix]
        if not np.isfinite(v).all() or not np.isfinite(t).all() or np.any(np.diff(t)<=0):raise ValueError('Invalid raw data: '+row['id'])
        row['t']=t;row['v']=v
    assign_groups(rows)
    from raw_v5 import feature_names
    names=feature_names()
    return rows,names,dict(dataset_csv_sha256=digest(meta_path),segments_csv_sha256=digest(raw_path),
        original_feature_source_sha256=digest(HERE/'original_source'/'sota_recovery'/'features.py'),
        raw_v5_source_sha256=digest(HERE/'raw_v5.py'),n_train=len(rows),n_anomaly=sum(r['y'] for r in rows),
        n_nominal=sum(1-r['y'] for r in rows),training_raw_measurements=sum(len(r['v']) for r in rows))


def assign_groups(rows):
    # Merge calendar days touched by the same parent. All channels from the same
    # UTC day stay together; a parent crossing midnight joins both days.
    parent={}
    def find(x):
        parent.setdefault(x,x)
        if parent[x]!=x:parent[x]=find(parent[x])
        return parent[x]
    for r in rows:
        a=int(r['t'][0]//86400);b=int(r['t'][-1]//86400)
        for d in range(a,b+1):parent[find(d)]=find(a)
    for r in rows:r['group']=str(find(int(r['t'][0]//86400)))


def make_folds(rows, indices, n_folds, seed):
    """Day-group-disjoint CV, with labels used only for training-fold balance."""
    from sklearn.model_selection import StratifiedGroupKFold
    indices=np.asarray(indices,int);groups=np.array([rows[i]['group'] for i in indices]);y=np.array([rows[i]['y'] for i in indices])
    if len(np.unique(groups))<n_folds:raise ValueError('Too few independent day groups')
    for retry in range(100):
        cv=StratifiedGroupKFold(n_splits=n_folds,shuffle=True,random_state=seed+retry)
        folds=[(indices[a],indices[b]) for a,b in cv.split(indices,y,groups)]
        if all(len(set(y[np.isin(indices,a)]))==2 and len(set(y[np.isin(indices,b)]))==2 for a,b in folds):
            for a,b in folds:
                assert not {rows[i]['group'] for i in a}&{rows[i]['group'] for i in b}
                # Days disjoint implies no overlapping raw timestamp interval.
            return folds
    raise ValueError('Cannot construct class-complete grouped folds; do not fall back to random splitting')


def inner_stop_split(rows, indices, seed):
    n=min(3,len(set(rows[i]['group'] for i in indices)))
    for k in range(n,1,-1):
        try:return make_folds(rows,indices,k,seed)[0]
        except ValueError:pass
    # Predeclared fixed budget when independent early-stop groups do not exist.
    # Never split the sole observation day or use outer-held labels.
    return None


def fit_channel_calibration(rows, indices):
    nominal=[rows[int(i)] for i in indices if rows[int(i)]['y']==0]
    if not nominal:raise ValueError('No nominal training examples for calibration')
    allv=np.concatenate([r['v'] for r in nominal]); chans={}
    for ch in CHANNELS:
        base=[r for r in nominal if r['channel']==ch]
        if not base:base=nominal
        v=np.concatenate([r['v'] for r in base]); med=float(np.median(v));q1,q3=np.quantile(v,[.25,.75]);s=max(float((q3-q1)/1.349),1e-9)
        gaps=np.concatenate([np.diff(r['t']) for r in base if len(r['t'])>1]) if any(len(r['t'])>1 for r in base) else np.asarray([1.])
        gaps=gaps[gaps>0];cad=max(float(np.median(gaps)),1e-6) if len(gaps) else 1.
        chans[ch]=(med,s,cad)
    return chans


def make_features(rows, indices, cal, expected_names):
    from raw_v5 import features, feature_names
    if list(expected_names)!=feature_names():raise ValueError('Feature schema changed')
    x=np.asarray([features(rows[int(i)],cal) for i in indices],np.float32)
    return np.clip(np.nan_to_num(x,nan=0,posinf=0,neginf=0),-1e9,1e9)


def context(rows,names, fit_indices,val_indices, cache_dir,provenance):
    """Calibration and 110 engineered features refit ONLY on this fold's fit set."""
    f=np.asarray(fit_indices,int);v=np.asarray(val_indices,int)
    if set(f.tolist())&set(v.tolist()):raise ValueError('CV leakage: overlapping fit/val')
    token=hashlib.sha256((sha_index(f)+'::'+sha_index(v)+'::'+provenance['dataset_csv_sha256']+'::'+provenance['segments_csv_sha256']+'::'+provenance['original_feature_source_sha256']+'::'+provenance['raw_v5_source_sha256']).encode()).hexdigest()[:24]
    p=Path(cache_dir)/f'features_{token}.npz';p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        with np.load(p,allow_pickle=False) as z:
            if not np.array_equal(z['fit_indices'],f) or not np.array_equal(z['val_indices'],v):raise ValueError('Cached feature context differs')
            return z['X_fit'],z['X_val']
    calibration=fit_channel_calibration(rows,f)
    xfit=make_features(rows,f,calibration,names);xval=make_features(rows,v,calibration,names)
    temporary=p.with_name(p.stem+'.partial.npz')
    np.savez_compressed(temporary,X_fit=xfit,X_val=xval,fit_indices=f,val_indices=v)
    temporary.replace(p)
    return xfit,xval
