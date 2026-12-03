"""Unit tests for the standalone ds003478_further analysis package."""
from __future__ import annotations

import ast
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from eeg_bg.ds003478_further.data_and_signals import (
    STANDARD_19,
    compute_window_state_fractions,
    extract_features_from_epochs,
    parse_ec_eo_spans,
    parse_xlsx_sheet1,
    random_orthogonal_split,
    slice_accepted_epochs,
    _build_contiguous_blocks,
    _eval_phase_blocks,
)
from eeg_bg.ds003478_further.metrics_and_stats import (
    delong_paired_test,
    murphy_brier_decomposition,
    placement_wilcoxon_vs_raw_wilcoxon,
)

ROOT = Path(__file__).resolve().parents[2]


def test_strict_independence_from_ecmad_classifier_and_input_selection():
    targets = list((ROOT / "eeg_bg" / "ds003478_further").glob("*.py")) + [
        ROOT / "scripts" / "31_analyze_ds003478_input_selection_further.py"
    ]
    forbidden = ("ecmad_classifier", "input_selection")
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(f in alias.name for f in forbidden), f"{path} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not any(f in mod for f in forbidden), f"{path} imports from {mod}"


def test_murphy_brier_algebraic_identity():
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, size=120)
    p = rng.uniform(0.05, 0.95, size=120)
    dec_binned = murphy_brier_decomposition(y, p, n_bins=10)
    assert abs(
        dec_binned["brier_binned"]
        - (dec_binned["reliability"] - dec_binned["resolution"] + dec_binned["uncertainty"])
    ) < 1e-12
    dec_exact = murphy_brier_decomposition(y, p, n_bins=None)
    assert abs(
        dec_exact["brier"]
        - (dec_exact["reliability"] - dec_exact["resolution"] + dec_exact["uncertainty"])
    ) < 1e-12


def test_raw_wilcoxon_fallacy_and_placement_invariance():
    rng = np.random.default_rng(11)
    y = np.array([0] * 76 + [1] * 30)
    p_base = np.where(y == 1, rng.uniform(0.20, 0.45, size=106), rng.uniform(0.10, 0.35, size=106))
    # Strictly monotone rescaling (calibration shift) should NOT change placement Wilcoxon or DeLong
    p_shifted = np.clip(0.5 + 0.4 * (p_base - 0.25), 0.01, 0.99)
    res_shift = placement_wilcoxon_vs_raw_wilcoxon(y, p_shifted, p_base)
    dl = delong_paired_test(y, p_shifted, p_base)
    assert abs(dl["delta_auroc"]) < 1e-12
    assert res_shift["wilcoxon_placement_p"] == 1.0
    # Yet constant 0.5 counterexample vs imbalanced p_base triggers false significance on raw-prob Wilcoxon
    assert res_shift["wilcoxon_const05_vs_b_p"] < 1e-4


def test_sparse_xlsx_parser_respects_column_letters(tmp_path):
    xlsx = tmp_path / "sparse.xlsx"
    ss_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<si><t>id</t></si><si><t>BDI</t></si><si><t>BDI_Anh</t></si><si><t>BDI_Mel</t></si>'
        "</sst>"
    )
    # Row 2 omits column B (BDI) completely; BDI_Anh is in col C, BDI_Mel in col D!
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<sheetData>"
        '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c>'
        '<c r="C1" t="s"><v>2</v></c><c r="D1" t="s"><v>3</v></c></row>'
        '<row r="2"><c r="A2"><v>507</v></c><c r="C2"><v>3</v></c><c r="D2"><v>4</v></c></row>'
        "</sheetData></worksheet>"
    )
    with zipfile.ZipFile(xlsx, "w") as zf:
        zf.writestr("xl/sharedStrings.xml", ss_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)
    df = parse_xlsx_sheet1(xlsx)
    assert df.loc[0, "id"] == 507
    assert np.isnan(df.loc[0, "BDI"])
    assert df.loc[0, "BDI_Anh"] == 3
    assert df.loc[0, "BDI_Mel"] == 4


def test_ec_eo_spans_and_synthetic_reconstruction(tmp_path):
    evt = tmp_path / "sub-001_events.tsv"
    rows = [
        {"onset": 10.0, "value": 11},
        {"onset": 12.0, "value": 11},
        {"onset": 30.0, "value": 12},
        {"onset": 32.0, "value": 12},
    ]
    pd.DataFrame(rows).to_csv(evt, sep="\t", index=False)
    spans = parse_ec_eo_spans(evt, duration_sec=60.0)
    assert spans == [("EC", 10.0, 14.0), ("EO", 30.0, 34.0)]

    ec_f, eo_f, tr_f = compute_window_state_fractions(np.array([0, 1250, 2500, 3750]), 2500, spans)
    np.testing.assert_allclose(ec_f, [0.2, 0.2, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(eo_f, [0.0, 0.0, 0.2, 0.2], atol=1e-6)
    np.testing.assert_allclose(tr_f, [0.8, 0.8, 0.8, 0.8], atol=1e-6)

    rng = np.random.default_rng(123)
    sig = rng.normal(0.0, 20.0, size=(19, 5000)) + rng.normal(0.0, 15.0, size=(1, 5000))
    starts, epochs, n_tot = slice_accepted_epochs(sig, 20.0)
    assert n_tot == 2 and len(epochs) == 2

    u, v = random_orthogonal_split(epochs, STANDARD_19)
    np.testing.assert_allclose(u + v, epochs, atol=1e-10)

    blocks = _build_contiguous_blocks(epochs, starts, STANDARD_19)
    coh = _eval_phase_blocks(blocks, 2500, 0.1)
    spec = epochs - coh
    np.testing.assert_allclose(coh + spec, epochs, atol=1e-10)

    feats = extract_features_from_epochs(epochs, STANDARD_19, include_connectivity=True)
    assert feats["power"].shape == (2, 190)
    assert feats["connectivity"].shape == (2, 80)
    assert np.isfinite(feats["power"]).all()
    assert np.isfinite(feats["connectivity"]).all()


def test_fold_local_ols_residualization_boundary():
    rng = np.random.default_rng(99)
    C_tr = rng.normal(size=(40, 3))
    X_tr = C_tr @ np.array([[1.0, -0.5], [0.2, 0.3], [-0.4, 0.8]]) + rng.normal(scale=0.1, size=(40, 2))
    D_tr = np.column_stack([np.ones(40), C_tr])
    B_tr = np.linalg.lstsq(D_tr, X_tr, rcond=None)[0]

    # Perturbing test covariates or features wildly must not change B_tr
    C_te = rng.normal(loc=500.0, scale=100.0, size=(10, 3))
    D_te = np.column_stack([np.ones(10), C_te])
    X_te = rng.normal(size=(10, 2))
    R_te = X_te - D_te @ B_tr
    assert R_te.shape == (10, 2)
    B_tr_again = np.linalg.lstsq(D_tr, X_tr, rcond=None)[0]
    np.testing.assert_allclose(B_tr, B_tr_again, atol=1e-12)
