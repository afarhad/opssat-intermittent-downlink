"""Strict, offline-only OPS-SAT ablation data/model helpers.

IMPORTANT: This module never reads official test labels or predictions.
"""
import csv
import hashlib
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np

THETA = 0.38876103526787764
THETA_GRID = [0.10, 0.20, 0.30, 0.35, 0.375, THETA, 0.40,
              0.425, 0.45, 0.50, 0.60, 0.70, 0.80, 0.90]
WIDTHS = {'D1': [512], 'D2': [512, 256], 'D3': [512, 256, 96],
          'D4': [512, 256, 128, 64]}
HIST_CFG = {'learning_rate': 0.035, 'max_leaf_nodes': 15,
            'min_samples_leaf': 14, 'l2_regularization': 5.0,
            'early_stopping': False}
SEEDS = [42, 43, 44, 45, 46]

# Verified against the exact positional feature emission order in the uploaded
# feature_builder.hpp (final 110-column offline/online matching feature schema).
# Families are named groups of original feature positions, never replacements.
DEFAULT_FAMILIES = {
    'spectral': list(range(95, 99)),  # four 128-point interpolation power bands
    'temporal': [6,7,8,9] + list(range(50,66)) + [68,74,75,76],
    'peak_counts': [11,12,13,14,15],
    'local_statistics': list(range(79,95)),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def json_dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, default=_json_default), encoding='utf-8')
    os.replace(tmp, path)


def _json_default(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))


def clean_float(v):
    return float(v) if np.isfinite(v) else None


def _json_spec(path):
    spec = json.loads(Path(path).read_text(encoding='utf-8'))
    if isinstance(spec, list):
        return {'feature_names': spec}
    if not isinstance(spec, dict):
        raise ValueError('feature specification must be a JSON list or dictionary')
    return spec


def discover_npz(run_dir, explicit=None):
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f'Prepared NPZ absent: {p}')
        return p
    d = Path(run_dir).expanduser().resolve()
    candidates = [d / 'prepared' / 'prepared_supervised.npz',
                  d / 'prepared_supervised.npz',
                  d / 'data' / 'prepared_supervised.npz']
    found = [p for p in candidates if p.is_file()]
    if not found:
        found = list(d.glob('**/prepared_supervised.npz'))
    if len(found) != 1:
        raise FileNotFoundError(f'Expected one prepared_supervised.npz in {d}; found {found}. '
                                'Use --npz to specify the exact file.')
    return found[0]


def discover_spec(run_dir, npz, explicit=None):
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f'Feature manifest absent: {p}')
        return p
    choices = [npz.parent / 'feature_spec.json',
               Path(run_dir) / 'prepared' / 'feature_spec.json',
               Path(run_dir) / 'feature_spec.json']
    found = [p for p in choices if p.is_file()]
    if not found:
        found = list(Path(run_dir).glob('**/feature_spec.json'))
    found = list(dict.fromkeys(str(p.resolve()) for p in found))
    if len(found) != 1:
        raise FileNotFoundError(f'Expected exactly one feature_spec.json: {found}. '
                                'Use --feature-spec to give the exact path.')
    return Path(found[0])


def _field(keys, schema, logical, aliases):
    if logical in schema:
        name = schema[logical]
        if name not in keys:
            raise KeyError(f'Mapping {logical}={name} not present in NPZ; keys={keys}')
        return name
    hits = [k for k in aliases if k in keys]
    if len(hits) != 1:
        raise KeyError(f'Cannot unambiguously identify {logical}; aliases present={hits}. '
                       f'Available NPZ keys={keys}. Provide --schema key_map.json.')
    return hits[0]


def load_dataset(npz_path, spec_path, schema_path=None, smoke=False):
    """Load ONLY fitting and development matrices; never dereference official-test labels.

    Preprocessed/scaled matrices must not be supplied as raw features.
    A JSON key map is supported to adapt alternative NPZ field names without code edits.
    """
    schema = json.loads(Path(schema_path).read_text(encoding='utf-8')) if schema_path else {}
    keymap = schema.get('keys', schema)
    spec = _json_spec(spec_path)
    with np.load(npz_path, allow_pickle=False) as z:
        keys = list(z.files)
        aliases = {
            'X_fit': ['X_fit','x_fit','X_train','x_train','X_tr','x_tr','X_train_raw','X_fit_raw','x_fit_raw'],
            'y_fit': ['y_fit','Y_fit','y_train','Y_train','y_tr','Y_tr','y_fit_binary'],
            'X_dev': ['X_dev','x_dev','X_val','x_val','X_valid','x_valid','X_validation','X_development','x_validation','X_val_raw','X_dev_raw'],
            'y_dev': ['y_dev','Y_dev','y_val','Y_val','y_valid','Y_valid','y_validation','y_development'],
        }
        # The existing OPS-SAT supervised v1 export saves a combined array:
        #   Xtab (2123,110), y (2123,), split (2123,) with train/val/test labels.
        # Read the split FIRST. Only fitting and development rows are selected
        # for models, scaler fitting, loss functions, and metrics; test rows are
        # never evaluated or used for experiment selection.
        combined_keys = {'Xtab', 'y', 'split'}
        separate_present = any(k in keys for k in aliases['X_fit'])
        if combined_keys.issubset(keys) and not separate_present:
            names_map = {'Xtab': keymap.get('Xtab', 'Xtab'),
                         'y': keymap.get('y', 'y'),
                         'split': keymap.get('split', 'split')}
            if not all(v in keys for v in names_map.values()):
                raise KeyError(f'Combined source mapping invalid: {names_map}, keys={keys}')
            split_raw = np.asarray(z[names_map['split']])
            if split_raw.ndim != 1:
                raise ValueError(f'Combined split labels must be 1D, got {split_raw.shape}')
            def normalize_label(v):
                if isinstance(v, bytes): v = v.decode('utf-8', errors='strict')
                return str(v).strip().lower()
            split_values = np.array([normalize_label(v) for v in split_raw])
            fit_labels = {'train', 'training', 'fit', 'fitting', 'tr'}
            dev_labels = {'val', 'valid', 'validation', 'dev', 'development'}
            test_labels = {'test', 'testing', 'holdout', 'heldout', 'held_out'}
            actual = set(split_values.tolist())
            unknown = actual - fit_labels - dev_labels - test_labels
            if unknown:
                raise ValueError(f'Unknown split names {sorted(unknown)}; do not guess training membership')
            fit_idx = np.flatnonzero(np.isin(split_values, list(fit_labels)))
            dev_idx = np.flatnonzero(np.isin(split_values, list(dev_labels)))
            test_idx = np.flatnonzero(np.isin(split_values, list(test_labels)))
            expected_fit, expected_dev = ((48, 16) if smoke else (1275, 319))
            if (len(fit_idx), len(dev_idx)) != (expected_fit, expected_dev):
                raise ValueError(f'Combined split counts: fitting={len(fit_idx)}, development={len(dev_idx)}, '
                                 f'test={len(test_idx)}; expected ({expected_fit},{expected_dev}) '
                                 f'for fitting/development. Original split must not be changed.')
            if not smoke and len(test_idx) != 529:
                raise ValueError(f'Expected 529 held-out rows in source, found {len(test_idx)}')
            # NumPy NPZ is a compressed array container: loading a combined member
            # decompresses the member, but we immediately index only fit/dev rows.
            # The test labels and feature rows never enter returned arrays.
            whole_x = np.asarray(z[names_map['Xtab']])
            whole_y = np.asarray(z[names_map['y']])
            if (whole_x.ndim != 2 or whole_x.shape[1] != 110 or
                    len(whole_x) != len(split_values) or
                    whole_y.ndim != 1 or len(whole_y) != len(split_values)):
                raise ValueError('Combined Xtab / y / split row alignment or dimensionality mismatch')
            arrays = {'X_fit': whole_x[fit_idx].copy(),
                      'X_dev': whole_x[dev_idx].copy(),
                      'y_fit': whole_y[fit_idx].copy(),
                      'y_dev': whole_y[dev_idx].copy()}
            selected = {'format': 'Xtab/y/split combined rows', **names_map,
                        'fit_rows': len(fit_idx), 'development_rows': len(dev_idx),
                        'held_out_rows_excluded': len(test_idx)}
            del whole_x, whole_y, split_raw, split_values
        else:
            selected = {name: _field(keys, keymap, name, alt) for name, alt in aliases.items()}
            arrays = {name: np.asarray(z[k]).copy() for name, k in selected.items()}
        npz_meta = {}
        for k in ['feature_names','feature_cols','columns','all_feature_names']:
            if k in keys:
                try:
                    possible = z[k].tolist()  # object arrays are rejected with allow_pickle=False
                    if isinstance(possible, list) and len(possible) == 110:
                        npz_meta['feature_names_key'] = k
                        npz_meta['feature_names'] = [str(x) for x in possible]
                except ValueError:
                    # Keep the safe, JSON-defined feature names; do NOT enable pickle loading.
                    npz_meta['feature_names_object_rejected'] = k
                break
        # Critical: y_test, X_test, test indices and test probabilities are never accessed.
    xfit, xdev = arrays['X_fit'], arrays['X_dev']
    yfit, ydev = arrays['y_fit'].reshape(-1), arrays['y_dev'].reshape(-1)
    if xfit.ndim != 2 or xdev.ndim != 2:
        raise ValueError('Expected 2D raw tabular matrices, not waveform tensors')
    if xfit.shape[1] != 110 or xdev.shape[1] != 110:
        raise ValueError(f'Expected 110 raw features; got {xfit.shape}, {xdev.shape}')
    if len(xfit) != len(yfit) or len(xdev) != len(ydev):
        raise ValueError('Row count mismatch between X and y')
    if (len(yfit), len(ydev)) != ((48, 16) if smoke else (1275, 319)):
        raise ValueError(f'Split sizes {(len(yfit), len(ydev))} differ from expected fitting/dev sizes')
    if not (np.all(np.isin(np.unique(yfit), [0,1])) and
            np.all(np.isin(np.unique(ydev), [0,1]))):
        raise ValueError('Labels must be 0/1')
    names = None
    for key in ('feature_names', 'all_feature_names', 'ordered_feature_names',
                'feature_columns', 'full_feature_names', 'columns', 'features', 'names'):
        if key not in spec:
            continue
        candidate = spec[key]
        if isinstance(candidate, dict):
            for subkey in ('full', 'all', 'F110', 'names', 'ordered'):
                if subkey in candidate:
                    candidate = candidate[subkey]
                    break
        if isinstance(candidate, list) and len(candidate) == 110:
            if all(isinstance(item, dict) and 'name' in item for item in candidate):
                candidate = [item['name'] for item in candidate]
            if all(isinstance(item, (str, int)) for item in candidate):
                names = [str(item) for item in candidate]
                break
    if names is None:
        raise ValueError('feature_spec.json must provide 110 ordered feature names; '
                         'inspect its keys and provide the actual schema rather than guessing')
    if len(names) != 110 or len(set(names)) != 110:
        raise ValueError(f'Feature manifest must have 110 unique ordered names, found {len(names)}')
    if 'feature_names' in npz_meta and names != npz_meta['feature_names']:
        raise ValueError('Feature name ORDER disagreement between prepared NPZ and feature manifest')
    if spec.get('scaled') is True or spec.get('normalized') is True:
        raise ValueError('Prepared X is marked scaled/normalized; raw inputs are required to refit training-only transforms')
    groups = feature_groups(spec, names, schema, xfit)
    assert all(len(groups[k]) == v for k,v in [('official',18),('engineered',83),('channel',9)])
    assert sorted(groups['official'] + groups['engineered'] + groups['channel']) == list(range(110))
    # Verify original channel one-hot, a strong guard against incorrect feature order.
    channels = np.asarray(xfit[:, groups['channel']], dtype=np.float64)
    if not (np.isfinite(channels).all() and
            np.all(np.isclose(channels, np.round(channels), atol=1e-6)) and
            np.all(np.isin(np.round(channels), [0,1])) and
            np.all(np.isclose(channels.sum(axis=1), 1, atol=1e-6))):
        raise ValueError('Selected nine channel columns are not one-hot on fitting rows: check feature order/groups')
    return dict(X_fit=np.asarray(xfit), X_dev=np.asarray(xdev),
                y_fit=np.asarray(yfit, np.int64), y_dev=np.asarray(ydev, np.int64),
                names=names, groups=groups, spec=spec, schema=schema,
                keys=selected, npz_metadata=npz_meta)


def feature_groups(spec, names, schema, xfit):
    """Never silently guess feature family roles from unrelated names."""
    grp = schema.get('groups', spec.get('groups', spec.get('feature_groups')))
    if isinstance(grp, dict) and {'official','engineered','channel'}.issubset(grp):
        result = {}
        for g in ['official','engineered','channel']:
            arr = grp[g]
            if isinstance(arr, dict):
                arr = arr.get('indices', arr.get('names'))
            if arr is None:
                raise ValueError(f'Invalid feature group {g}')
            result[g] = [int(i) if isinstance(i,(int,np.integer)) else names.index(str(i)) for i in arr]
    else:
        # Original, documented 18 + 83 + 9 order. Validate channel one-hot numerically
        # before accepting this convention. For any other ordering supply groups in --schema.
        result = {'official': list(range(18)), 'engineered': list(range(18,101)),
                  'channel': list(range(101,110))}
    for k, expected in [('official',18),('engineered',83),('channel',9)]:
        if len(result[k]) != expected or len(set(result[k])) != expected:
            raise ValueError(f'Invalid {k} group: expected {expected} unique names')
    if len(set(result['official']+result['engineered']+result['channel'])) != 110:
        raise ValueError('Feature groups overlap')
    return result


def feature_sets(groups):
    return {
        'F18': list(groups['official']),
        'F27': sorted(groups['official'] + groups['channel']),
        'F101': sorted(groups['official'] + groups['engineered']),
        'F110': list(range(110)),
    }


def preprocessing(xfit, xdev, cols):
    """Match the ORIGINAL SOTA pipeline: fit RobustScaler on float32 raw X,
    transform first; nan_to_num/clip afterwards. The original prepared Xtab
    is float32, and this dtype is preserved for scaler fitting.
    """
    from sklearn.preprocessing import RobustScaler
    a = np.asarray(xfit[:, cols])
    b = np.asarray(xdev[:, cols])
    scaler = RobustScaler(quantile_range=(10., 90.)).fit(a)
    x_tr = np.clip(np.nan_to_num(scaler.transform(a), nan=0, posinf=0, neginf=0), -15, 15).astype('float32')
    x_va = np.clip(np.nan_to_num(scaler.transform(b), nan=0, posinf=0, neginf=0), -15, 15).astype('float32')
    h_tr = np.clip(np.nan_to_num(a, nan=0, posinf=0, neginf=0), -1e7, 1e7)
    h_va = np.clip(np.nan_to_num(b, nan=0, posinf=0, neginf=0), -1e7, 1e7)
    if not all(np.isfinite(q).all() for q in (x_tr,x_va,h_tr,h_va)):
        raise ValueError('Nonfinite after transformations')
    return x_tr, x_va, h_tr, h_va, scaler


def fix_seed(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Preserve original sota_recovery.train.seed_all RNG behavior.


def make_mlp(input_dim, widths, dropout=.20):
    """Original-source-compatible D3: GELU on final hidden layer, NO final
    hidden dropout. First two hidden blocks may have LayerNorm/dropout.
    D1/D2/D4 are consistent depth variants, not originals.
    """
    import torch.nn as nn
    blocks=[]
    sizes=[int(input_dim)]+[int(w) for w in widths]
    for i,(di,do) in enumerate(zip(sizes[:-1],sizes[1:])):
        blocks.append(nn.Linear(di,do))
        if i<len(widths)-1:
            blocks.append(nn.LayerNorm(do))
        blocks.append(nn.GELU())
        if i<len(widths)-1:
            blocks.append(nn.Dropout(dropout))
    blocks.append(nn.Linear(sizes[-1],1))
    return nn.Sequential(*blocks)


def neural_complexity(model):
    import torch.nn as nn
    params = sum(p.numel() for p in model.parameters())
    macs = sum(m.in_features * m.out_features for m in model.modules() if isinstance(m, nn.Linear))
    return dict(mlp_parameters=params, mlp_dense_macs=macs,
                mlp_dense_flops_lower_bound=2*macs,
                counting_convention='Linear-matrix MACs; FLOPs=2*MACs; excludes LayerNorm/GELU/scaling and feature extraction')


def classifier_metrics(y, p, theta=THETA):
    from sklearn.metrics import (precision_score, recall_score, f1_score, average_precision_score,
        roc_auc_score, matthews_corrcoef, confusion_matrix, accuracy_score)
    p = np.asarray(p, np.float64)
    if len(y) != len(p) or not np.isfinite(p).all() or not np.all((p>=0)&(p<=1)):
        raise ValueError('Invalid prediction probabilities')
    pred = (p >= theta).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel().astype(int)
    return dict(threshold=float(theta), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
        precision=float(precision_score(y,pred,zero_division=0)),
        recall=float(recall_score(y,pred,zero_division=0)),
        f1=float(f1_score(y,pred,zero_division=0)),
        pr_auc=float(average_precision_score(y,p)) if len(np.unique(y))==2 else None,
        roc_auc=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,
        mcc=float(matthews_corrcoef(y,pred)),
        accuracy=float(accuracy_score(y,pred)),
        specificity=float(tn/(tn+fp)) if tn+fp else 0.0,
        fpr=float(fp/(tn+fp)) if tn+fp else 0.0,
        predicted_positive_fraction=float(pred.mean()))


def hist_structure(clf):
    """Inspect fitted sklearn HistGradientBoosting trees without modifying them."""
    preds = getattr(clf,'_predictors',None)
    if preds is None:
        return dict(hist_trees=int(getattr(clf, 'n_iter_',0)), hist_nodes=None,
                    hist_leaves=None, hist_mean_leaf_depth=None, hist_max_depth=None)
    nodes=leaves=0; depths=[]
    for group in preds:
        for p in group:
            a = p.nodes
            nodes += len(a)
            if 'is_leaf' in a.dtype.names:
                mask=np.asarray(a['is_leaf'],bool)
                leaves += int(mask.sum())
                depths.extend(np.asarray(a['depth'][mask],int).tolist())
            else:
                leaves=None
    return dict(hist_trees=sum(len(g) for g in preds), hist_nodes=int(nodes),
                hist_leaves=leaves, hist_mean_leaf_depth=float(np.mean(depths)) if depths else None,
                hist_max_depth=int(max(depths)) if depths else None)


def latency_cpu(model, x, framework, repeats=48, warmup=8):
    """Batch-one, warmed, single-thread CPU wall-clock latency (ms)."""
    import torch
    if framework == 'torch':
        cpu_model = model.to('cpu').eval()
        v = torch.as_tensor(np.asarray(x[:1],np.float32))
        with torch.inference_mode():
            for _ in range(warmup): cpu_model(v)
            arr=[]
            for i in range(repeats):
                st=time.perf_counter_ns(); cpu_model(v); arr.append((time.perf_counter_ns()-st)/1e6)
    else:
        v=np.asarray(x[:1], np.float64)
        for _ in range(warmup): model.predict_proba(v)
        arr=[]
        for i in range(repeats):
            st=time.perf_counter_ns(); model.predict_proba(v); arr.append((time.perf_counter_ns()-st)/1e6)
    return dict(cpu_p50_ms=float(np.median(arr)), cpu_p95_ms=float(np.percentile(arr,95)))


def write_csv(path, rows, fields=None):
    p=Path(path);p.parent.mkdir(parents=True, exist_ok=True)
    rows=list(rows)
    if not rows:
        raise ValueError(f'No data to write: {p}')
    if fields is None:
        fields=[]
        for r in rows:
            for k in r:
                if k not in fields: fields.append(k)
    with p.open('w', newline='', encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        writer.writeheader();writer.writerows(rows)


def env_summary():
    import torch, sklearn, scipy
    return dict(python=platform.python_version(),platform=platform.platform(),
        cpu=platform.processor(),torch=torch.__version__,sklearn=sklearn.__version__,
        numpy=np.__version__,scipy=scipy.__version__,cuda_available=bool(torch.cuda.is_available()),
        gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
