"""Export validated supervised fusion / MLP and CatBoost checkpoint, on development samples.

This is a scorer-only compatibility test. Feature construction is separate.
"""
import argparse,json
from pathlib import Path
import numpy as np
from joblib import load

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--model',choices=['fcnn18','mlp','fusion','fusion_transformer','catboost'],required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cpu')
    args=p.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    if args.model=='catboost':
        model=load(args.run_dir/'models'/args.model/'model.joblib')
        model.save_model(str(args.out),format='onnx')
        print('Exported CatBoost ONNX; verify ONNX Runtime probability output before integration:',args.out)
        return
    import torch
    try: import onnxruntime as ort
    except ImportError:raise RuntimeError('Install onnxruntime if needed in your existing environment, then retry parity')
    from .models import FusionNet,FusionTransformer,TabularMLP
    from .features import load_prepared
    from sklearn.preprocessing import RobustScaler
    item=torch.load(args.run_dir/'models'/args.model/'model.pt',map_location='cpu',weights_only=False)
    n_tab=int(item['n_tab']);model=(FusionNet(n_tab) if args.model=='fusion' else FusionTransformer(n_tab) if args.model=='fusion_transformer' else TabularMLP(n_tab))
    model.load_state_dict(item['state_dict']);model.eval()
    tab=torch.zeros((1,n_tab),dtype=torch.float32)
    wave=torch.zeros((1,4,128),dtype=torch.float32)
    channel=torch.zeros((1,),dtype=torch.int64)
    torch.onnx.export(model,(tab,wave,channel),str(args.out),
        input_names=['tabular_features','raw_waveform','channel_id'],
        output_names=['anomaly_logit'],opset_version=17,dynamo=False)
    p=load_prepared(args.run_dir/'prepared')
    scaler=load(args.run_dir/'tab_scaler.joblib')
    norm=np.clip(np.nan_to_num(scaler.transform(p['Xtab']),nan=0,posinf=0,neginf=0),-15,15).astype('float32')
    if args.model=='fcnn18':norm=norm[:,:18]
    ids=np.where(p['split']=='val')[0][:min(24,int(sum(p['split']=='val')))]
    if not len(ids):raise RuntimeError('No validation rows for export parity')
    with torch.no_grad():
        py=model(torch.from_numpy(norm[ids]),torch.from_numpy(p['Xwave'][ids]),
                 torch.from_numpy(p['channel_idx'][ids].astype('int64'))).numpy()
    session=ort.InferenceSession(str(args.out),providers=['CPUExecutionProvider'])
    got=[]
    for i in ids:
        ans=session.run(None,{'tabular_features':norm[i:i+1],
                              'raw_waveform':p['Xwave'][i:i+1],
                              'channel_id':p['channel_idx'][i:i+1].astype('int64')})[0]
        got.append(float(np.ravel(ans)[0]))
    error=float(np.max(np.abs(np.asarray(got)-py)))
    report={'model':args.model,'n':len(ids),'max_abs_logit_difference':error,'tolerance':1e-4,
            'passed':bool(error<=1e-4),'note':'Frozen model only; full-segment features are built externally.'}
    (args.out.parent/(args.out.stem+'_parity.json')).write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    if not report['passed']:raise SystemExit('ONNX PARITY FAILED')
if __name__=='__main__':main()
