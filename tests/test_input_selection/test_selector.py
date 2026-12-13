from copy import deepcopy

import joblib
import mne
import numpy as np
import pandas as pd
from scipy.signal import welch

from eeg_bg.config.settings import load_config
from eeg_bg.features.band_power import relative_band_power
from eeg_bg.features.connectivity import connectivity_features_for_layout
from eeg_bg.preprocessing.continuous import wiener_continuous_raw
from eeg_bg.input_selection.dataset import ROOT, inventory, prepare
from eeg_bg.input_selection.signals import (accepted_epochs, bank, block_windows, coherent_epochs,
                                             conditions, extract_features, reconstruct)
from eeg_bg.input_selection.model import FAMILIES, evaluate, fit, predict_records, select


def config():
    return load_config(ROOT/'configs/ds003478_input_selection.yaml')


def test_signal_equivalence():
    cfg = config()
    names = cfg['channels']['standard_19']
    rng = np.random.default_rng(42)
    data = rng.normal(size=(19,5000)) + rng.normal(size=(1,5000))
    starts, raw = accepted_epochs(data,cfg)
    prepared = block_windows(raw, starts, names, cfg)
    source = mne.io.RawArray(data*1e-6, mne.create_info(names,125,'eeg'), verbose=False)
    for phase in cfg['selection']['phases']:
        cfg['wiener']['phase_gate_threshold_rad'] = phase
        expected, _ = wiener_continuous_raw(source, cfg)
        coherent = coherent_epochs(prepared,2500,phase,cfg)
        specific = expected.get_data().reshape(19,2,2500).transpose(1,0,2)*1e6
        np.testing.assert_allclose(coherent+specific, raw, atol=1e-9)
    feats = extract_features(raw,names,cfg,FAMILIES)
    assert feats['power'].shape == (2,190)
    assert feats['connectivity'].shape == (2,80)
    ref = connectivity_features_for_layout(raw[0],names,125,names,cfg['selection']['pairs'],250)
    np.testing.assert_allclose(feats['connectivity'][0],ref,atol=1e-7)
    np.testing.assert_allclose(feats['power'][0,:10:2],
                               list(relative_band_power(raw[0,0],125).values()),atol=1e-7)
    f, psd = welch(raw[0,0],125,nperseg=250,window='boxcar')
    mask = (f>=.5)&(f<=4)
    np.testing.assert_allclose(feats['power'][0,1],np.log10(np.trapezoid(psd[mask],f[mask])),atol=1e-7)
    raw[:,0] = 0
    missing = extract_features(raw, names, cfg, ['connectivity'])['connectivity']
    assert np.isnan(missing[:,:10]).all()
    a = np.ones((2,3))
    np.testing.assert_array_equal(bank({'coherent_pi/power':a,'specific_pi/power':a*2},'combo_pi','power'),
                                  np.concatenate([a,2*a],axis=1))


def test_model_lifecycle(tmp_path):
    cfg = deepcopy(config())
    cfg['selection']['adapter'] = 'manifest'
    cfg['channels'].update(standard_19=['F3','F4'], channel_groups=[['F3','F4']])
    cfg['selection']['pairs'] = [['F3','F4']]
    rng = np.random.default_rng(29)
    rows = []
    for i in range(10):
        path = tmp_path/f'{i}_raw.fif'
        raw = mne.io.RawArray(rng.normal(scale=1e-6,size=(2,2500)),
                              mne.create_info(['F3','F4'],125,'eeg'),verbose=False)
        raw.save(path,verbose=False)
        rows.append(dict(participant_id=f'p{i}', recording_id=f'r{i}', path=path.name,
                         split='development' if i<8 else 'holdout',label=i%2))
    manifest = tmp_path/'input.csv'
    pd.DataFrame(rows).to_csv(manifest,index=False)
    records = inventory(cfg,manifest,False)
    assert records.groupby('participant_id').fold.nunique().eq(1).all()
    holdout = tmp_path/'8_raw.fif'
    hidden = tmp_path/'hidden.fif'
    holdout.rename(hidden)
    prepare(cfg,records,tmp_path,'test',1)
    select(cfg,records,tmp_path,'test')
    assert len(list(conditions(cfg))) == 22 and len(pd.read_csv(tmp_path/'leaderboard.csv')) == 44
    fit(cfg,records,tmp_path,'test')
    hidden.rename(holdout)
    evaluate(cfg,records,tmp_path,'test',1,True)
    bundle = joblib.load(tmp_path/'model.joblib')
    result = predict_records(bundle,[holdout])
    saved = pd.read_csv(tmp_path/'holdout_predictions.csv').set_index('participant')
    np.testing.assert_allclose(result['probability'],saved.loc['p8','auto'],atol=1e-9)


def test_missing_channels_and_discontinuous_windows():
    cfg = config()
    names = ['F3', 'F4']
    cfg['channels'].update(standard_19=['F3', 'F4', 'C3'], channel_groups=[names])
    cfg['selection']['pairs'] = [['F3', 'F4'], ['F3', 'C3']]
    rng = np.random.default_rng(3)
    data = rng.normal(size=(2, 7500))
    data[0, 2600] = 250
    starts, epochs = accepted_epochs(data, cfg)
    np.testing.assert_array_equal(starts, [0, 5000])
    blocks = block_windows(epochs, starts, names, cfg)
    np.testing.assert_allclose(
        coherent_epochs(blocks, 2500, 1., cfg),
        np.concatenate([coherent_epochs([block], 2500, 1., cfg) for block in blocks]),
    )
    assert len(blocks) == 2
    features = extract_features(epochs, names, cfg, FAMILIES)
    assert np.isnan(features['connectivity'][:, 10:]).all()
    assert np.isfinite(features['connectivity'][:, :10]).all()
    assert np.isnan(features['power'][:, 20:]).all()


def test_reconstruct_without_magnitude_limit_keeps_large_gain_candidates():
    n = 2500
    spectra = np.ones((1, n // 2 + 1))
    large = (0, 1.0, np.full((1, 251), 100.0), np.zeros((1, 251)), spectra)
    shape = (1, n)
    assert np.count_nonzero(reconstruct([large], shape, 1.0, None)) > 0
    assert not np.any(reconstruct([large], shape, 1.0, 50.0))
    assert np.count_nonzero(reconstruct([large], shape, 1.0, 100.0)) > 0
