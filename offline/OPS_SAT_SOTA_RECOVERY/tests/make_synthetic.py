"""Make synthetic OPS-SAT-shaped data for pipeline smoke tests only. Not real science results."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sota_recovery.features import ORIG_FEATURES,CHANNELS

def run(out, per_channel=36,seed=42):
    rng=np.random.default_rng(seed);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    raw=[];meta=[]
    for c,ch in enumerate(CHANNELS):
        for sid in range(1,per_channel+1):
            y=int(sid%5==0)
            flag=int(sid<=int(.75*per_channel))
            n=int(rng.integers(24,90))
            t=np.cumsum(rng.choice([1.,2.,5.,10.],size=n,p=[.65,.2,.1,.05]))
            v=np.sin(np.linspace(0,3.2*np.pi,n))*rng.uniform(.2,1)+rng.normal(0,.2,n)+c*.12
            if y:
                loc=int(rng.integers(3,max(4,n-4)))
                v[loc:min(n,loc+3)]+=rng.choice([-1,1])*4
            dif=np.diff(v)
            feature={
                'mean':np.mean(v),'var':np.var(v),'std':np.std(v),'skew':0,
                'kurtosis':0,'len':n,'duration':t[-1]-t[0],
                'len_weighted':n,'gaps_squared':np.square(np.maximum(np.diff(t)-1,0)).sum(),
                'var_div_duration':np.var(v)/max(t[-1]-t[0],1),
                'var_div_len':np.var(v)/max(n,1),
                'n_peaks':sum((v[1:-1]>v[:-2])&(v[1:-1]>v[2:])),
                'smooth10_n_peaks':1,'smooth20_n_peaks':1,'diff_peaks':2,'diff2_peaks':3,
                'diff_var':np.var(dif),'diff2_var':np.var(np.diff(v,2))}
            meta.append({'channel':ch,'segment':sid,'anomaly':y,'train':flag,**feature})
            for t1,v1 in zip(t,v):
                raw.append({'channel':ch,'segment':sid,'anomaly':y,'train':flag,
                            'timestamp':(pd.Timestamp('2022-01-01',tz='UTC')+pd.Timedelta(seconds=float(t1))).isoformat(),
                            'value':float(v1)})
    pd.DataFrame(raw).to_csv(out/'segments.csv',index=False)
    pd.DataFrame(meta).to_csv(out/'dataset.csv',index=False)
    print('Generated SYNTHETIC',len(meta),'segments and',len(raw),'measurements at',out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--per-channel',type=int,default=36)
    a=p.parse_args();run(a.out,a.per_channel)
