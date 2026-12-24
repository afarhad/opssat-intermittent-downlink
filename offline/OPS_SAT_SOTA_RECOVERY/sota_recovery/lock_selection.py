"""Lock validation-selected single model or fixed equal-weight ensemble before test."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from .evaluate import choose_threshold,evaluate

def main(argv=None):
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--models',help='comma-separated validated model names; auto selects top 3 PR-AUC models')
    args=ap.parse_args(argv)
    if (args.out/'locked_selection.json').exists():raise FileExistsError('Already locked; do not relock after test examination')
    tab=pd.read_csv(args.out/'validation_comparison.csv')
    if args.models: names=[v.strip() for v in args.models.split(',')]
    else:names=tab.sort_values('pr_auc',ascending=False).head(3)['model'].tolist()
    if any(n not in set(tab.model) for n in names):raise ValueError('Model not validated')
    arrays=[]; key=None; y=None
    for n in names:
        df=pd.read_csv(args.out/'models'/n/'validation_predictions.csv')
        if key is None:key=df.segment_id.tolist();y=df.y.to_numpy()
        elif key!=df.segment_id.tolist() or not np.array_equal(y,df.y.to_numpy()):
            raise ValueError('Validation predictions not aligned')
        arrays.append(df.score.to_numpy(dtype=float))
    blend=np.mean(arrays,axis=0)
    thresh=choose_threshold(y,blend)
    met=evaluate(y,blend,thresh)
    lock={'models':names,'threshold':thresh,'validation_metrics':met,
          'selection_rule':'Fixed equal-weight probability ensemble; threshold on development-validation only',
          'status':'locked before a single official test evaluation'}
    (args.out/'locked_selection.json').write_text(json.dumps(lock,indent=2))
    print(json.dumps(lock,indent=2))
if __name__=='__main__':main()
