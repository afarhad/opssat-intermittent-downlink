import json
import numpy as np
from sklearn.metrics import (average_precision_score,roc_auc_score,accuracy_score,
                             precision_score,recall_score,f1_score,matthews_corrcoef,confusion_matrix)

def choose_threshold(y,probs):
    """Select a threshold on validation labels only. A tie favors precision."""
    y=np.asarray(y,dtype=int);p=np.asarray(probs,dtype=float)
    if len(np.unique(y))<2:raise ValueError('Need both classes for threshold selection')
    # Every unique probability boundary is examined, avoiding arbitrary coarse grids
    unique=np.unique(np.clip(p,0,1))
    thresholds=np.r_[0,np.nextafter(unique,0),1.000001]
    best=(float('-inf'),float('-inf'),.5)
    for t in thresholds:
        pred=(p>=t).astype(int)
        f1=f1_score(y,pred,zero_division=0)
        prec=precision_score(y,pred,zero_division=0)
        candidate=(float(f1),float(prec),float(t))
        if candidate>best:best=candidate
    return best[2]

def evaluate(y,probs,threshold):
    y=np.asarray(y,dtype=int);probs=np.asarray(probs,dtype=float)
    yh=(probs>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,yh,labels=[0,1]).ravel().tolist()
    return {'n':len(y),'threshold':float(threshold),
            'f1':float(f1_score(y,yh,zero_division=0)),
            'precision':float(precision_score(y,yh,zero_division=0)),
            'recall':float(recall_score(y,yh,zero_division=0)),
            'accuracy':float(accuracy_score(y,yh)),
            'mcc':float(matthews_corrcoef(y,yh)),
            'pr_auc':float(average_precision_score(y,probs)) if len(np.unique(y))>1 else None,
            'roc_auc':float(roc_auc_score(y,probs)) if len(np.unique(y))>1 else None,
            'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}
