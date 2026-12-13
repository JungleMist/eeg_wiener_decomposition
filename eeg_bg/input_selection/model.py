"""Fold-local fitting, participant-level selection, inference and paired evaluation."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, roc_auc_score)
from xgboost import XGBClassifier

from .dataset import FAMILIES, atomic, cache_partition, record_path, requests_for, write_csv, write_json
from .fusion import (
    equal_weights,
    fuse_predictions,
    hard_weights,
    power_law_weights,
)
from .signals import bank, conditions, feature_names, recording_features
from .statistics import participant_fusion_weights


PARAMS = dict(objective='binary:logistic', n_estimators=300, max_depth=3, learning_rate=.05,
              subsample=1., colsample_bytree=1., reg_lambda=1., tree_method='hist',
              random_state=42, n_jobs=1, device='cpu')


def load_partition(records, out, split, models):
    rows, matrices = [], {key:[] for key in models}
    for r in records[records.split.eq(split)].itertuples():
        with np.load(record_path(out, split, r.recording_id)) as features:
            starts = features['starts']
            if not len(starts):
                continue
            rows.append(pd.DataFrame(dict(start=starts, participant=r.participant_id,
                                          record=r.recording_id, label=r.label, fold=r.fold)))
            # Materialize each single bank once per record, including combo inputs.
            cache = {k:features[k] for k in features.files if '/' in k}
            for key in matrices:
                family, candidate = key
                matrices[key].append(bank(cache, candidate, family))
    return pd.concat(rows, ignore_index=True), {k:np.concatenate(v) for k,v in matrices.items()}


def weights(rows):
    nwin = rows.groupby(['participant','record']).start.transform('size')
    nrec = rows.groupby('participant').record.transform('nunique')
    values = 1. / (nwin*nrec)
    return (values / values.mean()).to_numpy()


def aggregate(rows, probability):
    values = rows.assign(probability=np.asarray(probability, dtype=float)).groupby(['participant','record']).probability.mean()
    return values.groupby(level='participant').mean()


def train(matrix, rows):
    return XGBClassifier(**PARAMS).fit(matrix, rows.label, sample_weight=weights(rows))


def threshold(labels, probability):
    candidates = np.unique(np.r_[0.5, probability, np.nextafter(max(probability), np.inf)])
    return float(min(candidates, key=lambda t: (-balanced_accuracy_score(labels, probability >= t),
                                                abs(t-.5), t)))


def selection_weights(cfg, labels, oof, selected):
    """Freeze weights on development participants. Old configs omit fusion."""
    spec = cfg['selection'].get('fusion') or {}
    strategy = str(spec.get('strategy', 'equal'))
    if strategy == 'equal':
        return equal_weights()
    if strategy == 'gated_power_law':
        return participant_fusion_weights(
            labels, oof['power', selected['power']], oof['connectivity', selected['connectivity']],
            tau=float(spec.get('tau', 0.1)), gamma=float(spec.get('gamma', 2.0)),
            n_boot=int(cfg['selection'].get('bootstrap_samples', 2000)),
        )
    auc_power = roc_auc_score(labels, oof['power', selected['power']])
    auc_connectivity = roc_auc_score(
        labels, oof['connectivity', selected['connectivity']]
    )
    if strategy == 'hard':
        return hard_weights(auc_power, auc_connectivity)
    if strategy == 'power_law':
        return power_law_weights(
            auc_power,
            auc_connectivity,
            float(spec.get('tau', 0.1)),
            float(spec.get('gamma', 2.0)),
        )
    raise ValueError(f'Unsupported fusion strategy: {strategy}')


def select(cfg, records, out, run_id):
    candidates = list(conditions(cfg))
    models = [(f,k) for f in FAMILIES for k,_,_ in candidates]
    rows, matrices = load_partition(records, out, 'development', models)
    subjects = rows[['participant','label','fold']].drop_duplicates().set_index('participant').sort_index()
    leaderboard, all_oof, selected, gaps = [], {}, {}, {}
    for family in FAMILIES:
        scores = {}
        for candidate, _, _ in candidates:
            matrix = matrices[family, candidate]
            probs = pd.Series(np.nan, index=subjects.index)
            auc = []
            for fold in range(3):
                valid = rows.fold.to_numpy() == fold
                model = train(matrix[~valid], rows.loc[~valid])
                pred = aggregate(rows.loc[valid], model.predict_proba(matrix[valid])[:,1])
                probs.loc[pred.index] = pred
                auc.append(roc_auc_score(subjects.loc[pred.index, 'label'], pred))
            if probs.isna().any():
                raise ValueError('Incomplete out-of-fold predictions')
            scores[candidate] = float(np.mean(auc))
            leaderboard.append(dict(family=family, candidate=candidate, mean_auroc=scores[candidate],
                                    fold_0=auc[0], fold_1=auc[1], fold_2=auc[2], features=matrix.shape[1],
                                    missing_fraction=float(np.isnan(matrix).mean())))
            all_oof[family, candidate] = probs
        selected[family] = next(k for k in scores if max(scores.values())-scores[k] <= 1e-6)
        ranked = sorted(scores.values(), reverse=True)
        gaps[family] = ranked[0]-ranked[1]
        print(f'{family}: {selected[family]} (three-fold AUROC {scores[selected[family]]:.4f})', flush=True)
    weights = selection_weights(cfg, subjects.label, all_oof, selected)
    raw = {f: 'raw' for f in FAMILIES}
    raw_weights = (selection_weights(cfg, subjects.label, all_oof, raw)
                   if weights.strategy == 'gated_power_law' and selected != raw else weights)
    thresholds = {}
    for name, mapping, vote in (
        ('auto', selected, weights),
        ('raw', raw, raw_weights),
    ):
        prediction = fuse_predictions(
            all_oof['power', mapping['power']].to_numpy(),
            all_oof['connectivity', mapping['connectivity']].to_numpy(),
            vote,
        )
        thresholds[name] = threshold(subjects.label, prediction)
    output = subjects.copy()
    for (family, key), values in all_oof.items():
        output[f'{family}/{key}'] = values
    write_csv(out/'development_oof.csv', output.reset_index())
    write_csv(out/'leaderboard.csv', pd.DataFrame(leaderboard).sort_values(['family','mean_auroc'], ascending=[True,False]))
    write_json(out/'selection.json', dict(run_id=run_id, selected=selected, thresholds=thresholds,
                                         fusion=weights.as_dict(), raw_fusion=raw_weights.as_dict(),
                                         top_two_gap=gaps,
                                         candidate_fits=len(models)*3))


def fit(cfg, records, out, run_id):
    selection = json.loads((out/'selection.json').read_text())
    if selection['run_id'] != run_id:
        raise ValueError('Selection and run identity differ')
    models = list(dict.fromkeys([*selection['selected'].items(), *((f,'raw') for f in FAMILIES)]))
    rows, matrices = load_partition(records, out, 'development', models)
    estimators, columns = {}, {}
    for family, candidate in models:
        key = family, candidate
        estimators[key] = train(matrices[key], rows)
        names = feature_names(cfg, family)
        columns[key] = ([f'{branch}/{n}' for branch in ('coherent','specific') for n in names]
                        if candidate.startswith('combo_') else names)
    fusion_weights = selection.get('fusion') or equal_weights().as_dict()
    bundle = dict(**selection, config=cfg, models=estimators, columns=columns, params=PARAMS,
                  positive_label=cfg['selection']['positive_label'],
                  vote_weights=[float(fusion_weights['power']), float(fusion_weights['connectivity'])])
    bundle.setdefault('fusion', fusion_weights)
    with atomic(out/'model.joblib') as f:
        joblib.dump(bundle, f)


def _frozen_vote(bundle, name='auto'):
    if name == 'raw' and 'raw_fusion' in bundle:
        return bundle['raw_fusion']
    if bundle.get('fusion'):
        return bundle['fusion']
    power, connectivity = bundle.get('vote_weights', [.5, .5])
    return dict(power=power, connectivity=connectivity)


def predict_records(bundle, paths):
    """All supplied paths belong to one subject. No labels or training data required."""
    requests = requests_for(bundle['selected'].items())
    probs = {f:[] for f in FAMILIES}
    for path in paths:
        features = recording_features(path, bundle['config'], requests)
        if not len(features['starts']):
            continue
        for f,k in bundle['selected'].items():
            matrix = bank(features, k, f)
            probs[f].append(float(bundle['models'][f,k].predict_proba(matrix)[:,1].astype(float).mean()))
    if not probs['power']:
        raise ValueError('No accepted EEG windows')
    result = {f:float(np.mean(p)) for f,p in probs.items()}
    result['probability'] = float(fuse_predictions(
        result['power'], result['connectivity'], _frozen_vote(bundle)))
    result['threshold'] = bundle['thresholds']['auto']
    result['prediction'] = int(result['probability'] >= result['threshold'])
    return result


def summary(y, p, cut):
    pred = p >= cut
    tn,fp,fn,tp = confusion_matrix(y, pred, labels=[0,1]).ravel().tolist()
    return dict(auroc=roc_auc_score(y,p), ap=average_precision_score(y,p),
                balanced_accuracy=balanced_accuracy_score(y,pred), f1=f1_score(y,pred,zero_division=0),
                sensitivity=tp/(tp+fn), specificity=tn/(tn+fp), tn=tn, fp=fp, fn=fn, tp=tp, threshold=cut)


def paired_bootstrap(y, auto, raw):
    rng = np.random.default_rng(42)
    low, high = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    a = rng.choice(high, (2000,len(high)), replace=True)
    b = rng.choice(low, (2000,len(low)), replace=True)
    def auc(p):
        diff = p[a][:,:,None] - p[b][:,None,:]
        return ((diff > 0) + .5*(diff == 0)).mean(axis=(1,2))
    x, z = auc(auto), auc(raw)
    return {name:np.quantile(v,[.025,.975]).tolist() for name,v in [('auto',x),('raw',z),('delta',x-z)]}


def evaluate(cfg, records, out, run_id, workers, smoke):
    bundle = joblib.load(out/'model.joblib')
    if bundle['run_id'] != run_id:
        raise ValueError('Frozen bundle and current run differ')
    cache_partition(cfg, records, out, 'holdout', requests_for(bundle['models']), run_id, workers)
    rows, matrices = load_partition(records, out, 'holdout', bundle['models'])
    df = rows[['participant','label']].drop_duplicates().set_index('participant').sort_index()
    for f in FAMILIES:
        for name, k in [('auto',bundle['selected'][f]), ('raw','raw')]:
            pred = bundle['models'][f,k].predict_proba(matrices[f,k])[:,1].astype(float)
            df[f'{name}_{f}'] = aggregate(rows,pred)
    metrics = {}
    for name in ('auto','raw'):
        df[name] = fuse_predictions(df[name+'_power'], df[name+'_connectivity'],
                                    _frozen_vote(bundle, name))
        df[name+'_prediction'] = (df[name] >= bundle['thresholds'][name]).astype(int)
        metrics[name] = summary(df.label, df[name], bundle['thresholds'][name])
    delta = metrics['auto']['auroc']-metrics['raw']['auroc']
    intervals = paired_bootstrap(df.label.to_numpy(), df.auto.to_numpy(), df.raw.to_numpy())
    single = {f:roc_auc_score(df.label,df['auto_'+f]) for f in FAMILIES}
    if all(k == 'raw' for k in bundle['selected'].values()):
        np.testing.assert_array_equal(df.auto, df.raw)
    write_csv(out/'holdout_predictions.csv', df.reset_index())
    write_json(out/'holdout_metrics.json', dict(metrics=metrics, paired_delta=delta, ci95=intervals,
               single_auroc=single, n_subjects=len(df), positives=int(df.label.sum()),
               prevalence=float(df.label.mean()), bootstrap_samples=2000))
    vote = _frozen_vote(bundle)
    report = ['# ECMAD–XGBoost 独立留出评估', '',
              '运行类型：开发集子集工程验证。' if smoke else '运行类型：固定历史基准复测。',
              '', f"阳性定义：{bundle['positive_label']}。测试 {len(df)} 人，阳性 {int(df.label.sum())} 人。",
              f"功率选择 {bundle['selected']['power']}，连接性选择 {bundle['selected']['connectivity']}。",
              f"开发集冻结的功率权重为 {vote['power']:.4f}，连接性权重为 {vote['connectivity']:.4f}。",
              '', '| 模型 | AUROC [95% CI] | AP | 平衡准确率 | 灵敏度 | 特异度 | F1 | TN/FP/FN/TP |',
              '|---|---|---|---|---|---|---|---|']
    for name,m in metrics.items():
        lo, hi = intervals[name]
        report.append(f"| {name} | {m['auroc']:.4f} [{lo:.4f}, {hi:.4f}] | {m['ap']:.4f} | "
                      f"{m['balanced_accuracy']:.4f} | {m['sensitivity']:.4f} | {m['specificity']:.4f} | "
                      f"{m['f1']:.4f} | {m['tn']}/{m['fp']}/{m['fn']}/{m['tp']} |")
    lo, hi = intervals['delta']
    report.extend(['',f'自动选择相对 Raw 的配对 AUROC 差值为 {delta:+.4f}，95% 区间 [{lo:+.4f}, {hi:+.4f}]。',
                   f"单支 AUROC：功率 {single['power']:.4f}，连接性 {single['connectivity']:.4f}。",
                   f'每名阳性受试者对应 {100/df.label.sum():.1f} 个百分点的灵敏度变化。',
                   '区间来自按类别分层、受试者配对的 2,000 次 bootstrap。逐例结果见 holdout_predictions.csv。'])
    if lo <= 0 <= hi:
        report.append('配对区间覆盖零，本次留出结果尚不能确认自动选择提高了分类效能。')
    with atomic(out/'report.md','w') as f:
        f.write('\n'.join(report)+'\n')
