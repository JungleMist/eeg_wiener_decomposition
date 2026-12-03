"""Dataset adapters, subject folds and resumable record-local feature caches."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from .signals import conditions, recording_features

ROOT = Path(__file__).resolve().parents[2]
FAMILIES = ('power', 'connectivity')


@contextmanager
def atomic(path, mode='wb'):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode=mode, dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            yield f
            f.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def write_json(path, value):
    with atomic(path, 'w') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)


def write_csv(path, frame):
    with atomic(path, 'w') as f:
        frame.to_csv(f, index=False)


def ds003478_records(cfg, data_dir):
    participants = pd.read_csv(data_dir / 'participants.tsv', sep='\t')
    participants['eligible'] = participants.BDI.le(13) | participants.BDI.ge(20)
    if participants.participant_id.duplicated().any():
        raise ValueError('Duplicate BIDS ID')
    included = participants[participants.eligible].sort_values('participant_id').copy()
    included['label'] = included.BDI.ge(20).astype(int)
    _, test = train_test_split(included, stratify=included.label, test_size=.2, random_state=42)
    included['split'] = np.where(included.participant_id.isin(test.participant_id), 'holdout', 'development')
    sources = sorted(data_dir.glob('sub-*/eeg/*_task-Rest_run-*_eeg.set'))
    records = pd.DataFrame([dict(participant_id=p.parents[1].name, recording_id=p.stem,
                                 path=str(p.resolve())) for p in sources])
    if set(records.participant_id) != set(participants.participant_id):
        raise ValueError('Raw recordings and participant inventory disagree')
    records = records.merge(included[['participant_id','label','split']], validate='many_to_one')
    historical = pd.read_csv(ROOT / cfg['selection']['historical_records'])
    if set(records.recording_id) != set(historical.recording_id):
        raise ValueError('Raw and historical recording sets disagree')
    compare = records.merge(historical, on=['recording_id','participant_id','label'], validate='one_to_one')
    if len(compare) != len(records) or not (compare.split_x.eq('holdout') == compare.split_y.eq('test')).all():
        raise ValueError('Historical holdout or identities disagree')
    return records.merge(historical[['recording_id','n_epochs']], validate='one_to_one').rename(
        columns={'n_epochs':'expected_windows'})


def inventory(cfg, data_dir, smoke):
    adapter = cfg['selection']['adapter']
    if adapter == 'ds003478':
        records = ds003478_records(cfg, data_dir)
    elif adapter == 'manifest':
        records = pd.read_csv(data_dir, dtype={'participant_id':str, 'recording_id':str})
        records['path'] = [str((data_dir.parent / p).resolve()) for p in records.path]
    else:
        raise ValueError(f'Unknown adapter: {adapter}')
    if (records[['participant_id','recording_id','path','label','split']].isna().any().any()
            or records.recording_id.duplicated().any() or records.path.duplicated().any()
            or set(records.label) != {0, 1} or set(records.split) != {'development','holdout'}):
        raise ValueError('Invalid manifest identities, labels or partitions')
    subjects = records[['participant_id','label','split']].drop_duplicates().sort_values('participant_id')
    if subjects.participant_id.duplicated().any():
        raise ValueError('Participant in multiple partitions or with conflicting labels')
    if smoke:
        sample = subjects[subjects.split.eq('development')].groupby('label').head(5).copy()
        sample.loc[sample.groupby('label').tail(1).index, 'split'] = 'holdout'
        records = records.drop(columns='split').merge(sample, validate='many_to_one')
        subjects = sample
    development = subjects[subjects.split.eq('development')].copy()
    if development.label.value_counts().min() < 3 or development.label.nunique() != 2:
        raise ValueError('Three-fold selection needs at least three subjects per class')
    if subjects[subjects.split.eq('holdout')].label.nunique() != 2:
        raise ValueError('Holdout requires both classes')
    folds = StratifiedKFold(3, shuffle=True, random_state=42)
    subjects = subjects.copy()
    subjects['fold'] = -1
    for i, (_, valid) in enumerate(folds.split(development, development.label)):
        subjects.loc[development.index[valid], 'fold'] = i
    return records.merge(subjects, validate='many_to_one').sort_values('recording_id').reset_index(drop=True)


def fingerprint(cfg, records, smoke):
    sources = []
    for name in records.path:
        path = Path(name)
        files = [path]
        if path.suffix.lower() == '.set' and path.with_suffix('.fdt').exists():
            files.append(path.with_suffix('.fdt'))
        for f in files:
            stat = f.stat()
            sources.append([str(f), stat.st_size, stat.st_mtime_ns])
    versions = {p:importlib.metadata.version(p) for p in ('numpy','scipy','pandas','mne','xgboost','scikit-learn')}
    modules = {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(Path(__file__).parent.glob('*.py'))}
    info = dict(config=cfg, smoke=smoke, records=records.to_dict('records'), sources=sources,
                versions=versions, implementation=modules)
    info['id'] = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
    return info


def requests_for(models):
    requests = {}
    for family, candidate in models:
        requests.setdefault(candidate, set()).add(family)
    return requests


def record_path(out, split, record_id):
    key = hashlib.sha256(record_id.encode()).hexdigest()
    return out / 'features' / split / (key + '.npz')


def cache_record(args):
    record, cfg, requests, destination, identity = args
    if destination.exists():
        with np.load(destination) as cache:
            if str(cache['identity']) != identity:
                raise ValueError(f'Stale record cache: {destination}')
            starts = cache['starts']
    else:
        features = recording_features(record['path'], cfg, requests)
        starts = features['starts']
        if 'expected_windows' in record and len(starts) != record['expected_windows']:
            raise ValueError(f"Historical count mismatch for {record['recording_id']}: {len(starts)}")
        with atomic(destination) as f:
            np.savez(f, identity=identity, **features)
    return [(record['participant_id'], record['recording_id'], int(s)) for s in starts]


def cache_partition(cfg, records, out, split, requests, identity, workers):
    subset = records[records.split.eq(split)]
    tasks = [(r, cfg, requests, record_path(out, split, r['recording_id']), identity)
             for r in subset.to_dict('records')]
    if workers == 1:
        windows = list(map(cache_record, tasks))
    else:
        with ProcessPoolExecutor(workers) as pool:
            windows = []
            for i, batch in enumerate(pool.map(cache_record, tasks), start=1):
                windows.append(batch)
                if i % 10 == 0 or i == len(tasks):
                    print(f'{split} features {i}/{len(tasks)}', flush=True)
    frame = pd.DataFrame([row for group in windows for row in group],
                         columns=['participant_id','recording_id','start_sample'])
    if set(frame.participant_id) != set(subset.participant_id):
        raise ValueError('Participant without retained windows')
    write_csv(out / f'{split}_windows.csv', frame)
    return frame


def prepare(cfg, records, out, identity, workers):
    requests = {key: FAMILIES for key, _, _ in conditions(cfg)}
    return cache_partition(cfg, records, out, 'development', requests, identity, workers)
