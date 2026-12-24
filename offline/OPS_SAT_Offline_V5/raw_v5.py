"""Label-blind parent representations. Subwindows NEVER become training examples."""
import numpy as np
from original_source.sota_recovery.features import waveform_and_features,CHANNELS,ORIG_FEATURES

def hampel(v):
    padded=np.pad(v,(3,3),mode='edge');w=np.lib.stride_tricks.sliding_window_view(padded,7)
    m=np.median(w,axis=1);mad=np.median(np.abs(w-m[:,None]),axis=1)*1.4826
    # Do not flatten isolated deviations when the local scale is exactly zero.
    return np.where((mad>1e-12)&(np.abs(v-m)>3*mad),m,v)

def descriptor(t,z):
    n=len(z);dt=np.diff(t);dz=np.diff(z);duration=max(float(t[-1]-t[0]),1e-6)
    q=np.quantile(z,[.05,.25,.5,.75,.95]);sd=float(np.std(z))
    slope=float(np.dot(t-t.mean(),z-z.mean())/(np.sum((t-t.mean())**2)+1e-12))
    # time-weighted values do not interpolate across a missing-data gap.
    weighted=np.average(z[:-1],weights=dt) if len(dt) and dt.sum()>0 else z.mean()
    return np.array([z.mean(),sd,*q,np.ptp(z),np.median(np.abs(z-q[2])),slope,
        np.mean(np.abs(dz)) if n>1 else 0,np.max(np.abs(dz)) if n>1 else 0,
        float(weighted),float(np.mean(z*z)),np.log1p(n),np.log1p(duration)],float)

D_NAMES=['mean','std','q05','q25','median','q75','q95','range','mad','trend','mean_jump','max_jump','time_mean','energy','log_n','log_duration']

def aggregate(t,z,pieces):
    ds=np.array([descriptor(t[idx],z[idx]) for idx in pieces if len(idx)])
    return np.r_[ds.mean(0),ds.std(0),ds.max(0),np.log1p(len(ds))]

def partitions(t,z,kind,cadence):
    n=len(z)
    if kind=='multi':
        # Four scale levels. Overlap is inside a single parent only.
        return [a for k in (1,2,4,8) for a in np.array_split(np.arange(n),min(k,n))]
    if kind=='gap':cuts=np.flatnonzero(np.diff(t)>5*cadence)+1
    elif kind=='adaptive':
        # Fixed label-blind robust jump criterion; at most 7 cuts, >=4 samples/side.
        d=np.abs(np.diff(z));m=np.median(d) if len(d) else 0
        s=1.4826*np.median(np.abs(d-m)) if len(d) else 0
        cand=np.flatnonzero(d>max(4.,m+6*s))+1
        cuts=[]
        for k in cand[np.argsort(d[cand-1])[::-1]]:
            if 4<=k<=n-4 and all(abs(k-c)>=4 for c in cuts):cuts.append(int(k))
            if len(cuts)==7:break
        cuts=np.sort(cuts)
    else:raise ValueError(kind)
    return np.split(np.arange(n),cuts)

def feature_names():
    _,_,old=waveform_and_features(np.arange(8.),np.arange(8.),(0,1,1),128)
    names=ORIG_FEATURES+old+['channel_'+c for c in CHANNELS]
    names+=['filtered_'+x for x in old]
    for group in ('gap','multi','adaptive'):
        names += [group+'_'+a+'_'+d for a in ('mean','std','max') for d in D_NAMES]+[group+'_log_parts']
    return names

def features(r,cal):
    t=r['t'];v=r['v'];c=cal[r['channel']]
    _,old,_=waveform_and_features(t,v,c,128)
    _,filtered,_=waveform_and_features(t,hampel(v),c,128)
    z=np.clip((v-c[0])/max(c[1],1e-9),-50,50)
    out=[r['official'],old,np.eye(9)[CHANNELS.index(r['channel'])],filtered]
    for kind in ('gap','multi','adaptive'):out.append(aggregate(t,z,partitions(t,z,kind,c[2])))
    return np.concatenate(out)
