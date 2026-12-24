"""OPS-SAT supervised segment-level inputs. No labels enter features.

The fixed-length waveform uses ALL observed values within a completed segment.
This is a segment classifier, not a validated ongoing-reception window model.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

CHANNELS = ['CADC0872','CADC0873','CADC0874','CADC0884','CADC0886','CADC0888','CADC0890','CADC0892','CADC0894']
ORIG_FEATURES = ['mean','var','std','skew','kurtosis','len','duration',
                 'len_weighted','gaps_squared','var_div_duration','var_div_len',
                 'n_peaks','smooth10_n_peaks','smooth20_n_peaks',
                 'diff_peaks','diff2_peaks','diff_var','diff2_var']

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

def split_dev(df, seed=42):
    """Reproduce EMCE v1 channel x class 20% development-validation split.
    Requires dataset.csv unshuffled original order.
    """
    rng=np.random.default_rng(seed)
    splits=np.where(df['train'].to_numpy(dtype=int)==0,'test','train').astype('<U8')
    for (ch,lab), group in df[df.train==1].groupby(['channel','anomaly']):
        idx=group.index.to_numpy()
        rng.shuffle(idx)
        n=len(idx)
        nval=min(n-1,max(1,round(n*.20))) if n>1 else 0
        splits[idx[:nval]]='val'
    return splits

def _safe(v):
    v=np.asarray(v,dtype=np.float64)
    v=np.nan_to_num(v,nan=0.0,posinf=0.0,neginf=0.0)
    return np.clip(v,-1e10,1e10)

def _moments(x):
    x=_safe(x)
    if not len(x):return [0.]*8
    q=np.quantile(x,[.05,.25,.5,.75,.95]);mn=float(np.mean(x))
    sd=float(np.std(x)); mad=float(np.median(np.abs(x-q[2])))
    return [mn,sd,mad,*map(float,q)]

def waveform_and_features(t,values,scaler,window=128):
    """Compute waveform [4,L] and signal descriptors on one entire segment.
    Segment amplitude is channel normalized with parameters fitted from development train.
    """
    n=len(values)
    if n==0:raise ValueError('Empty telemetry segment')
    v=_safe(values)
    t=_safe(t)
    z=np.clip((v-scaler[0])/max(scaler[1],1e-9),-50,50)
    dt=np.diff(t); dt=np.maximum(dt,0)
    denom=float(max(scaler[2],1e-6))
    relgap=np.log1p(np.clip(dt/denom,0,1e6))
    jumps=np.diff(z)
    deriv=jumps/np.maximum(dt,denom*.05) * denom
    raw_index=np.arange(n,dtype=float)
    grid=np.linspace(0,max(n-1,0),window)
    zinterp=np.interp(grid,raw_index,z)
    if n>1:
        gapinterp=np.interp(grid,raw_index,np.r_[0,relgap])
        derivinterp=np.interp(grid,raw_index,np.r_[0,np.clip(deriv,-25,25)])
    else:gapinterp=np.zeros(window);derivinterp=np.zeros(window)
    zinterp=np.clip(zinterp,-25,25)
    diffinterp=np.clip(derivinterp,-25,25)
    raw=np.stack([zinterp,diffinterp,np.clip(gapinterp,0,20),np.linspace(0,1,window)],axis=0).astype('float32')
    duration=max(0,float(t[-1]-t[0]))
    centered=z-np.median(z)
    absdiff=np.abs(jumps)
    # features are deliberately label-blind; support short and constant sequences
    sigma=float(np.std(z))
    feats=[]
    names=[]
    def add(label,x):
        if np.ndim(x)==0:
            feats.append(float(x));names.append(label)
        else:
            for k,vv in enumerate(x):feats.append(float(vv));names.append(f'{label}_{k}')
    add('scaled_value',_moments(z))
    add('abs_value',_moments(np.abs(z)))
    add('diff',_moments(jumps))
    add('absdiff',_moments(absdiff))
    add('slope',_moments(deriv))
    add('gaplog',_moments(relgap))
    add('amplitude_range',np.ptp(z))
    add('n',n)
    add('duration_s',duration)
    add('nonzero_fraction',np.mean(np.abs(z)>1e-3))
    add('zero_fraction',np.mean(np.abs(v)<1e-10))
    add('jump_gt_1',np.mean(absdiff>1) if len(absdiff) else 0)
    add('jump_gt_2',np.mean(absdiff>2) if len(absdiff) else 0)
    add('jump_gt_4',np.mean(absdiff>4) if len(absdiff) else 0)
    add('gap_gt_2',np.mean(dt>2*denom) if len(dt) else 0)
    add('gap_gt_5',np.mean(dt>5*denom) if len(dt) else 0)
    add('gap_gt_10',np.mean(dt>10*denom) if len(dt) else 0)
    if len(z)>1:
        centered_z=z-z.mean()
        add('autocorr1',float(np.dot(centered_z[:-1],centered_z[1:])/(np.dot(centered_z,centered_z)+1e-8)))
        add('sign_flip',np.mean(np.signbit(centered[1:])!=np.signbit(centered[:-1])))
    else:
        add('autocorr1',0);add('sign_flip',0)
    for radius in [4,8,16,32]:
        if n>=radius:
            a=z[-radius:];b=z[:radius]
            add(f'last_mean_{radius}',np.mean(a))
            add(f'last_std_{radius}',np.std(a))
            add(f'first_mean_{radius}',np.mean(b))
            add(f'first_std_{radius}',np.std(b))
        else:
            for nm in ['last_mean','last_std','first_mean','first_std']:
                add(f'{nm}_{radius}',0)
    # shape frequencies on normalized sampling index, not physical frequency
    power=np.abs(np.fft.rfft(zinterp-zinterp.mean()))**2
    norm=max(float(power.sum()),1e-9)
    for a,b in [(1,4),(4,12),(12,32),(32,len(power))]:
        add(f'power_{a}_{b}',power[a:b].sum()/norm)
    add('peak_to_peak_per_std',np.ptp(z)/(sigma+.1))
    add('local_spikes',np.mean((np.abs(np.diff(z,2))>2)) if n>2 else 0)
    arr=np.asarray(feats,dtype='float32')
    return raw, np.nan_to_num(arr,nan=0,posinf=0,neginf=0),names

def load_files(data_dir):
    data_dir=Path(data_dir)
    raw=pd.read_csv(data_dir/'segments.csv')
    meta=pd.read_csv(data_dir/'dataset.csv')
    for label,df,need in [
        ('segments.csv',raw,{'channel','segment','timestamp','value','anomaly','train'}),
        ('dataset.csv',meta,{'channel','segment','anomaly','train'})]:
        miss=need-set(df.columns)
        if miss:raise ValueError(f'{label} missing required fields: {sorted(miss)}')
    raw['timestamp']=pd.to_datetime(raw.timestamp,utc=True,errors='raise',format='mixed')
    raw['value']=pd.to_numeric(raw.value,errors='raise')
    meta=meta.reset_index(drop=True)
    if raw.duplicated(['channel','segment','timestamp']).any():
        raise ValueError('Repeated timestamp within a segment')
    if meta.duplicated(['channel','segment']).any():
        raise ValueError('Repeated segment metadata key')
    chk=raw.merge(meta[['channel','segment','anomaly','train']],on=['channel','segment'],
                  how='left',validate='many_to_one',indicator=True,suffixes=('','_meta'))
    if (chk['_merge']!='both').any() or (chk.anomaly!=chk.anomaly_meta).any() or (chk.train!=chk.train_meta).any():
        raise ValueError('Raw and segment-level label/partition mismatch')
    if raw[['channel','segment']].drop_duplicates().shape[0]!=len(meta):
        raise ValueError('Some metadata rows have no raw data')
    return raw.sort_values(['channel','segment','timestamp'],kind='mergesort'),meta

def make_dataset(data_dir,out,seed=42,window=128):
    data_dir=Path(data_dir);out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    raw, meta=load_files(data_dir)
    splits=split_dev(meta,seed=seed)
    meta['split']=splits
    # existing full-segment features are from authors' file; numeric list checked by name
    present=[x for x in ORIG_FEATURES if x in meta.columns]
    if len(present)!=18: raise ValueError(f'Expected all 18 benchmark features, got {present}')
    devtrain=set(zip(meta.loc[meta.split=='train','channel'].astype(str),meta.loc[meta.split=='train','segment'].astype(str)))
    normaltrain=set(zip(meta.loc[(meta.split=='train')&(meta.anomaly==0),'channel'].astype(str),meta.loc[(meta.split=='train')&(meta.anomaly==0),'segment'].astype(str)))
    raw['segkey']=list(zip(raw.channel.astype(str),raw.segment.astype(str)))
    base=raw[raw.segkey.isin(normaltrain)]
    if base.empty:raise ValueError('Missing normal development-training observations')
    globalmedian=float(base.value.median());globalq=float((base.value.quantile(.75)-base.value.quantile(.25))/1.349)
    channel_cal={}
    for channel in CHANNELS:
        sub=base[base.channel==channel]
        if sub.empty:sub=base
        v=sub.value.to_numpy(dtype=float)
        med=float(np.median(v)); q1,q3=np.quantile(v,[.25,.75]);scale=max(float((q3-q1)/1.349),1e-9)
        g=[]
        for (_, _), gg in sub.groupby(['channel','segment'],sort=False):
            ts=gg.timestamp.astype('int64').to_numpy(dtype=float)/1e9
            dd=np.diff(ts);g.extend(dd[dd>0].tolist())
        cadence=max(float(np.median(g)),1e-6) if g else 1.0
        channel_cal[channel]=(med,scale,cadence)
    groups={(str(ch),str(seg)):g for (ch,seg),g in raw.groupby(['channel','segment'],sort=False)}
    Xtab=[]; Xwave=[]; labels=[]; channels=[]; ids=[]; all_names=None
    for row in meta.itertuples(index=False):
        ch=str(row.channel);seg=str(row.segment)
        if ch not in CHANNELS:raise ValueError('Unexpected channel '+ch)
        gg=groups[(ch,seg)]
        ts=gg.timestamp.astype('int64').to_numpy(dtype='float64')/1e9
        wave,extra,enames=waveform_and_features(ts,gg.value.to_numpy(dtype=float),channel_cal[ch],window)
        if all_names is None:all_names=enames
        xbase=np.array([getattr(row,nam) for nam in present],dtype=float)
        onehot=np.eye(len(CHANNELS))[CHANNELS.index(ch)]
        Xtab.append(np.r_[np.nan_to_num(xbase,nan=0,posinf=0,neginf=0),extra,onehot].astype('float32'))
        Xwave.append(wave);labels.append(int(row.anomaly));channels.append(CHANNELS.index(ch));ids.append(f'{ch}::{seg}')
    Xtab=np.asarray(Xtab,dtype='float32');Xwave=np.asarray(Xwave,dtype='float32')
    Xtab=np.clip(np.nan_to_num(Xtab,nan=0,posinf=0,neginf=0),-1e9,1e9)
    output={'Xtab':Xtab,'Xwave':Xwave,'y':np.asarray(labels,dtype='int8'),
            'channel_idx':np.asarray(channels,dtype='int8'),'split':splits,
            'segment_ids':np.asarray(ids,dtype='str')}
    np.savez_compressed(out/'prepared_supervised.npz',**output)
    (out/'feature_spec.json').write_text(json.dumps({
        'feature_names':present+enames+[f'channel_{c}' for c in CHANNELS],
        'n_train':int(np.sum(splits=='train')),'n_val':int(np.sum(splits=='val')),'n_test':int(np.sum(splits=='test')),
        'channel_calibration':channel_cal, 'seed':seed, 'waveform_shape':[4,window],
        'benchmark_features':'18 complete-segment features already in official dataset.csv',
        'source_sha256':{name:digest(data_dir/name) for name in ['segments.csv','dataset.csv']},
        'important':'Completed-segment supervised classification; not equivalent to streaming packet inference.'},indent=2))
    return output

def load_prepared(dir):
    path=Path(dir)/'prepared_supervised.npz'
    with np.load(path,allow_pickle=False) as d:
        return {k:d[k] for k in d.files}
