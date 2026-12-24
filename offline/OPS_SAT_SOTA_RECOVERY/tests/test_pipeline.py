"""Invariant checks on entirely synthetic telemetry, with no downloads."""
import tempfile
import numpy as np
from pathlib import Path
from tests.make_synthetic import run
from sota_recovery.features import make_dataset,load_prepared,split_dev,waveform_and_features
from sota_recovery.evaluate import choose_threshold,evaluate
from sota_recovery.models import FusionNet,FusionTransformer,TabularMLP
import torch

def main():
    with tempfile.TemporaryDirectory() as d:
        data=Path(d)/'data';pre=Path(d)/'prepared';run(data,per_channel=14)
        x=make_dataset(data,pre)
        v=load_prepared(pre)
        assert len(v['y'])==126
        assert v['Xwave'].shape==(126,4,128)
        assert len(v['Xtab'])==len(v['y'])
        assert sum(v['split']=='test')>0
        assert sum(v['split']=='val')>0
        assert np.isfinite(v['Xtab']).all()
        assert np.isfinite(v['Xwave']).all()
        assert not np.array_equal(v['y'],v['Xtab'][:,-1])
        nfeat=v['Xtab'].shape[1]
        for typ in [FusionNet,FusionTransformer,TabularMLP]:
            model=typ(nfeat).eval()
            with torch.no_grad():
                yy=model(torch.from_numpy(v['Xtab'][:4]),torch.from_numpy(v['Xwave'][:4]),
                         torch.from_numpy(v['channel_idx'][:4].astype('int64')))
            assert yy.shape==(4,),yy.shape
            assert torch.isfinite(yy).all()
        for v1 in (np.asarray([1.]),np.asarray([1.,2.])):
            raw,stats,names=waveform_and_features(np.arange(len(v1)),v1,(0,1,1),128)
            assert raw.shape==(4,128)
            assert len(stats)==len(names)
        threshold=choose_threshold(np.asarray([0,1,0,1]),np.asarray([.1,.9,.4,.6]))
        assert evaluate([0,1,0,1],[.1,.9,.4,.6],threshold)['f1']==1.0
    print('PASS: synthetic schema, partition, input shapes, neural forward, short segments, metrics')
if __name__=='__main__':main()
