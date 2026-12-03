"""Leakage-free experiments 0-5 for ds003478 further statistical and physiological analysis."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.linear_model import RidgeCV
from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from .data_and_signals import (
    PAIRS,
    PHASE_TAGS,
    STANDARD_19,
    candidate_catalog,
    feature_names,
    load_regime_bank,
    recording_cache_path,
    write_csv,
    write_json,
)
from .metrics_and_stats import (
    bh_fdr,
    binary_metrics,
    cuzick_trend_test,
    delong_paired_test,
    expit,
    fit_logistic_irls,
    holm_adjust,
    incremental_value_and_reclassification,
    logit,
    paired_inference_battery,
)

XGB_PARAMS = dict(
    objective="binary:logistic",
    n_estimators=300,
    max_depth=3,
    learning_rate=0.05,
    subsample=1.0,
    colsample_bytree=1.0,
    reg_lambda=1.0,
    tree_method="hist",
    random_state=42,
    n_jobs=1,
    device="cpu",
)


def compute_window_weights(rows: pd.DataFrame) -> np.ndarray:
    nwin = rows.groupby(["participant_id", "recording_id"])["start"].transform("size")
    nrec = rows.groupby("participant_id")["recording_id"].transform("nunique")
    w = 1.0 / (nwin * nrec)
    return (w / w.mean()).to_numpy(dtype=np.float64)


def aggregate_probs_to_subject(rows: pd.DataFrame, prob: np.ndarray) -> pd.Series:
    df = rows[["participant_id", "recording_id"]].copy()
    df["prob"] = np.asarray(prob, dtype=np.float64)
    rec_mean = df.groupby(["participant_id", "recording_id"], sort=True)["prob"].mean()
    return rec_mean.groupby(level="participant_id").mean()


def aggregate_features_to_subject(rows: pd.DataFrame, X: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """Equal-weight per-recording average, then equal-weight per-subject average (NaN-safe)."""
    sub_ids = sorted(rows["participant_id"].unique())
    rec_groups = rows.groupby(["participant_id", "recording_id"], sort=True).indices
    rec_by_sub: dict[str, list[np.ndarray]] = {s: [] for s in sub_ids}
    for (pid, _rid), idxs in rec_groups.items():
        block = X[idxs]
        with np.errstate(invalid="ignore"):
            rec_by_sub[pid].append(np.nanmean(block, axis=0))
    out_X = np.empty((len(sub_ids), X.shape[1]), dtype=np.float32)
    meta_rows = []
    sub_meta = (
        rows[["participant_id", "label", "bdi_group", "hist_split"]]
        .drop_duplicates("participant_id")
        .set_index("participant_id")
    )
    for i, pid in enumerate(sub_ids):
        stacked = np.vstack(rec_by_sub[pid])
        with np.errstate(invalid="ignore"):
            out_X[i] = np.nanmean(stacked, axis=0).astype(np.float32)
        m = sub_meta.loc[pid]
        meta_rows.append(
            {
                "participant_id": pid,
                "label": int(m["label"]),
                "bdi_group": m["bdi_group"],
                "hist_split": m["hist_split"],
            }
        )
    return pd.DataFrame(meta_rows), out_X


def optimal_threshold(y: np.ndarray, p: np.ndarray) -> float:
    cands = np.unique(np.r_[0.5, p, np.nextafter(np.max(p), np.inf)])
    return float(
        min(cands, key=lambda t: (-balanced_accuracy_score(y, p >= t), abs(t - 0.5), t))
    )


def fit_nonneg_stacked_logistic(
    y_train: np.ndarray, z_power: np.ndarray, z_conn: np.ndarray, l2: float = 1.0
) -> np.ndarray:
    """Convex non-negative L2 logistic meta-learner: P(y=1) = expit(b0 + w1*z_p + w2*z_c), w1,w2>=0."""
    y = np.asarray(y_train, dtype=np.float64)
    X = np.column_stack([z_power, z_conn])

    def _loss(params: np.ndarray) -> tuple[float, np.ndarray]:
        b0, w1, w2 = params
        eta = np.clip(b0 + w1 * X[:, 0] + w2 * X[:, 1], -30.0, 30.0)
        mu = expit(eta)
        nll = -np.mean(y * np.log(np.clip(mu, 1e-12, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - mu, 1e-12, 1.0)))
        loss = float(nll + 0.5 * l2 * (w1**2 + w2**2) / len(y))
        diff = (mu - y) / len(y)
        grad = np.array(
            [
                np.sum(diff),
                np.sum(diff * X[:, 0]) + l2 * w1 / len(y),
                np.sum(diff * X[:, 1]) + l2 * w2 / len(y),
            ],
            dtype=np.float64,
        )
        return loss, grad

    res = minimize(
        _loss,
        x0=np.array([0.0, 0.5, 0.5]),
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None), (0.0, None), (0.0, None)],
    )
    return res.x


def _fit_xgb(X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray | None = None) -> XGBClassifier:
    model = XGBClassifier(**XGB_PARAMS)
    model.fit(X_tr, y_tr, sample_weight=w_tr)
    return model


def fit_fold_platt(
    y_train: np.ndarray, p_in: np.ndarray, p_out: np.ndarray, p_br: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Monotone fold-local logistic calibration to remove cross-fold intercept/scale drift."""
    lp_in = logit(p_in)
    X_in = np.column_stack([np.ones(len(lp_in)), lp_in])
    beta, _ = fit_logistic_irls(X_in, y_train, l2=1e-2)
    slope = max(float(beta[1]), 0.0)
    intercept = float(beta[0])
    cal_in = expit(intercept + slope * lp_in)
    cal_out = expit(intercept + slope * logit(p_out))
    cal_br = expit(intercept + slope * logit(p_br)) if p_br is not None else None
    return cal_in, cal_out, cal_br


def _eval_candidate_fold_worker(task: tuple) -> tuple:
    """Fit inner CV + outer model for one (outer_fold, family, candidate)."""
    (
        outer_k,
        fam,
        cand,
        X_tr,
        y_tr,
        w_tr,
        rows_tr,
        inner_folds,
        X_te,
        rows_te,
        X_br,
        rows_br,
        train_subs,
        test_subs,
    ) = task
    with threadpool_limits(limits=1):
        inner_oof = pd.Series(np.nan, index=train_subs, dtype=np.float64)
        inner_aucs = []
        sub_arr = rows_tr["participant_id"].to_numpy()
        for val_subs in inner_folds:
            val_mask = np.isin(sub_arr, val_subs)
            m_in = _fit_xgb(X_tr[~val_mask], y_tr[~val_mask], w_tr[~val_mask] if w_tr is not None else None)
            p_val = m_in.predict_proba(X_tr[val_mask])[:, 1]
            if rows_tr["start"].iloc[0] >= 0:
                s_val = aggregate_probs_to_subject(rows_tr.iloc[val_mask], p_val)
            else:
                s_val = pd.Series(p_val, index=rows_tr.iloc[val_mask]["participant_id"].to_numpy())
            inner_oof.loc[s_val.index] = s_val
            y_val_sub = rows_tr.iloc[val_mask].drop_duplicates("participant_id").set_index("participant_id").loc[s_val.index, "label"]
            inner_aucs.append(float(roc_auc_score(y_val_sub, s_val)))

        m_out = _fit_xgb(X_tr, y_tr, w_tr)
        p_te = m_out.predict_proba(X_te)[:, 1]
        if rows_te["start"].iloc[0] >= 0:
            s_te = aggregate_probs_to_subject(rows_te, p_te)
        else:
            s_te = pd.Series(p_te, index=rows_te["participant_id"].to_numpy())

        s_br = None
        if X_br is not None and len(X_br) > 0:
            p_br = m_out.predict_proba(X_br)[:, 1]
            if rows_br["start"].iloc[0] >= 0:
                s_br = aggregate_probs_to_subject(rows_br, p_br)
            else:
                s_br = pd.Series(p_br, index=rows_br["participant_id"].to_numpy())

    return (
        outer_k,
        fam,
        cand,
        float(np.mean(inner_aucs)),
        inner_oof.to_dict(),
        s_te.loc[test_subs].to_dict(),
        s_br.to_dict() if s_br is not None else {},
    )


def run_audit_stage(
    subjects_df: pd.DataFrame,
    records_df: pd.DataFrame,
    cache_audit_df: pd.DataFrame,
    baseline_dir: Path,
    out_dir: Path,
) -> dict:
    """Experiment 0: Baseline feature parity check, baseline prediction audit, and cohort/state audit."""
    print("Running Experiment 0: Parity & Baseline Audit", flush=True)
    # 1. Read-only parity check against 10 development files in results/ds003478_input_selection
    dev_recs = records_df[records_df["hist_split"] == "development"].head(10)
    parity_rows = []
    max_diff_overall = 0.0
    for rec in dev_recs.itertuples(index=False):
        key = hashlib.sha256(rec.recording_id.encode()).hexdigest()
        base_npz = baseline_dir / "features" / "development" / f"{key}.npz"
        new_npz = recording_cache_path(out_dir / "cache", rec.recording_id)
        if not base_npz.exists():
            continue
        with np.load(base_npz, allow_pickle=False) as zb, np.load(new_npz, allow_pickle=False) as zn:
            for k in ("raw/power", "raw/connectivity", "coherent_0.1/power", "specific_0.1/power", "coherent_0.05/connectivity"):
                diff = float(np.nanmax(np.abs(zb[k] - zn[f"whole_20s/{k}"])))
                max_diff_overall = max(max_diff_overall, diff)
                parity_rows.append({"recording_id": rec.recording_id, "key": k, "max_abs_diff": diff})
    parity_info = {
        "n_checked_pairs": len(parity_rows),
        "max_abs_diff": max_diff_overall,
        "parity_passed": bool(len(parity_rows) > 0 and max_diff_overall < 1e-4),
    }
    write_json(out_dir / "tables" / "exp0_parity_verification.json", parity_info)
    if not parity_info["parity_passed"]:
        raise RuntimeError(f"Parity verification failed: {parity_info}")

    # 2. Baseline holdout & development OOF audit
    hold = pd.read_csv(baseline_dir / "holdout_predictions.csv")
    sel = json.loads((baseline_dir / "selection.json").read_text())
    oof = pd.read_csv(baseline_dir / "development_oof.csv")
    oof["auto_power"] = oof[f"power/{sel['selected']['power']}"]
    oof["auto_connectivity"] = oof[f"connectivity/{sel['selected']['connectivity']}"]
    oof["raw_power"] = oof["power/raw"]
    oof["raw_connectivity"] = oof["connectivity/raw"]
    oof["auto"] = 0.5 * (oof["auto_power"] + oof["auto_connectivity"])
    oof["raw"] = 0.5 * (oof["raw_power"] + oof["raw_connectivity"])

    audit_rows = []
    for split_name, df in (("holdout_N22", hold), ("development_oof_N84", oof)):
        y = df["label"].to_numpy(dtype=int)
        for col in ("auto", "raw", "auto_power", "raw_power", "auto_connectivity", "raw_connectivity"):
            thr = sel["thresholds"]["auto"] if col == "auto" else (sel["thresholds"]["raw"] if col == "raw" else 0.5)
            m = binary_metrics(y, df[col].to_numpy(dtype=np.float64), threshold=thr)
            m.update(split=split_name, model=col)
            audit_rows.append(m)
    audit_df = pd.DataFrame(audit_rows)
    write_csv(out_dir / "tables" / "exp0_baseline_holdout_audit.csv", audit_df)

    paired_rows = []
    for split_name, df in (("holdout_N22", hold), ("development_oof_N84", oof)):
        y = df["label"].to_numpy(dtype=int)
        for name, col_a, col_b in (
            ("auto_vs_raw", "auto", "raw"),
            ("auto_power_vs_raw_power", "auto_power", "raw_power"),
            ("auto_conn_vs_raw_conn", "auto_connectivity", "raw_connectivity"),
            ("raw_power_vs_auto", "raw_power", "auto"),
        ):
            res = paired_inference_battery(y, df[col_a].to_numpy(), df[col_b].to_numpy(), n_boot=5000, n_perm=5000)
            res.update(split=split_name, comparison=name)
            paired_rows.append(res)
    write_csv(out_dir / "tables" / "exp0_baseline_paired_tests.csv", pd.DataFrame(paired_rows))

    # 3. Cohort, run, state mixing, and SCID cross-tab audit
    state_summary = (
        cache_audit_df.groupby(["bdi_group", "run"], sort=True)
        .agg(
            n_recordings=("recording_id", "size"),
            mean_duration_sec=("duration_sec", "mean"),
            mean_whole_total=("whole_total_windows", "mean"),
            mean_whole_accepted=("whole_accepted_windows", "mean"),
            mean_rejection_rate=("whole_rejection_rate", "mean"),
            mean_ec_frac=("whole_mean_ec_frac", "mean"),
            mean_eo_frac=("whole_mean_eo_frac", "mean"),
            mean_trans_frac=("whole_mean_trans_frac", "mean"),
            mean_ec_10s_acc=("ec_accepted_windows", "mean"),
            mean_eo_10s_acc=("eo_accepted_windows", "mean"),
        )
        .reset_index()
    )
    write_csv(out_dir / "tables" / "exp0_cohort_and_state_audit.csv", state_summary)

    scid_ct = (
        subjects_df[subjects_df["bdi_group"].isin(["low", "bridge", "high"])]
        .groupby(["bdi_group", "SCID"], dropna=False)
        .size()
        .reset_index(name="n_subjects")
    )
    write_csv(out_dir / "tables" / "exp0_scid_bdi_crosstab.csv", scid_ct)

    return {"parity": parity_info, "baseline_holdout": audit_rows[:6]}


def _evaluate_nested_strategies(
    rows: pd.DataFrame,
    mats: dict[tuple[str, str], np.ndarray],
    sub_df: pd.DataFrame,
    outer_splits: list[tuple[np.ndarray, np.ndarray]],
    *,
    workers: int,
    prefix_label: str,
    bridge_rows: pd.DataFrame | None = None,
    bridge_mats: dict[tuple[str, str], np.ndarray] | None = None,
    epoch_level: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run 10-fold nested CV across all 44 candidates and return (summary_df, paired_df, oof_df, sel_freq_df)."""
    cands = candidate_catalog()
    families = ("power", "connectivity")
    sub_arr = rows["participant_id"].to_numpy()
    y_all_rows = rows["label"].to_numpy(dtype=int)
    w_all = compute_window_weights(rows) if epoch_level else None
    sub_meta = sub_df.set_index("participant_id")

    tasks = []
    fold_metadata = []
    for k, (tr_idx, te_idx) in enumerate(outer_splits):
        train_subs = sub_df.iloc[tr_idx]["participant_id"].tolist()
        test_subs = sub_df.iloc[te_idx]["participant_id"].tolist()
        y_tr_sub = sub_meta.loc[train_subs, "label"].to_numpy(dtype=int)
        inner_skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42 + k)
        inner_folds = [
            [train_subs[i] for i in val_i] for _, val_i in inner_skf.split(train_subs, y_tr_sub)
        ]
        fold_metadata.append((k, train_subs, test_subs, y_tr_sub))

        tr_mask = np.isin(sub_arr, train_subs)
        te_mask = np.isin(sub_arr, test_subs)
        rows_tr = rows.loc[tr_mask].copy()
        rows_te = rows.loc[te_mask].copy()
        if not epoch_level:
            rows_tr["start"] = -1
            rows_te["start"] = -1
        w_tr = w_all[tr_mask] if w_all is not None else None
        y_tr = y_all_rows[tr_mask]

        rows_br = None
        if bridge_rows is not None and len(bridge_rows) > 0:
            rows_br = bridge_rows.copy()
            if not epoch_level:
                rows_br["start"] = -1

        for fam in families:
            for cand in cands:
                X_full = mats[(fam, cand)]
                X_br = bridge_mats[(fam, cand)] if bridge_mats is not None and len(bridge_mats[(fam, cand)]) > 0 else None
                tasks.append(
                    (
                        k,
                        fam,
                        cand,
                        X_full[tr_mask],
                        y_tr,
                        w_tr,
                        rows_tr,
                        inner_folds,
                        X_full[te_mask],
                        rows_te,
                        X_br,
                        rows_br,
                        train_subs,
                        test_subs,
                    )
                )

    results_map: dict[tuple[int, str, str], tuple[float, dict, dict, dict]] = {}
    if workers <= 1:
        for res in map(_eval_candidate_fold_worker, tasks):
            k, fam, cand, mean_in_auc, in_oof, out_p, br_p = res
            results_map[(k, fam, cand)] = (mean_in_auc, in_oof, out_p, br_p)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for res in pool.map(_eval_candidate_fold_worker, tasks):
                k, fam, cand, mean_in_auc, in_oof, out_p, br_p = res
                results_map[(k, fam, cand)] = (mean_in_auc, in_oof, out_p, br_p)

    strategy_names = [
        "raw_equal",
        "raw_power_only",
        "raw_conn_only",
        "ecmad_hard_equal",
        "ecmad_power_only",
        "ecmad_conn_only",
        "ecmad_top3_equal",
        "ecmad_top3_stacked",
    ]
    oof_preds = {s: pd.Series(np.nan, index=sub_df["participant_id"], dtype=np.float64) for s in strategy_names}
    oof_thresh = {s: [] for s in strategy_names}
    bridge_acc = {s: [] for s in strategy_names}
    sel_records = []
    meta_weights_records = []

    # Also store per-candidate pooled OOF AUROCs across outer folds
    cand_oof = {(fam, cand): pd.Series(np.nan, index=sub_df["participant_id"], dtype=np.float64) for fam in families for cand in cands}

    for k, train_subs, test_subs, y_tr_sub in fold_metadata:
        for fam in families:
            for cand in cands:
                cand_oof[(fam, cand)].loc[test_subs] = pd.Series(results_map[(k, fam, cand)][2])

        best_cand = {}
        top3_cands = {}
        for fam in families:
            scores = {c: results_map[(k, fam, c)][0] for c in cands}
            ranked = sorted(cands, key=lambda c: (-scores[c], cands.index(c)))
            best_cand[fam] = ranked[0]
            top3_cands[fam] = ranked[:3]
            sel_records.append(
                {
                    "regime": prefix_label,
                    "outer_fold": k,
                    "family": fam,
                    "selected_top1": ranked[0],
                    "top1_inner_auc": scores[ranked[0]],
                    "top2": ranked[1],
                    "top3": ranked[2],
                }
            )

        def _get_in(fam: str, cand: str) -> np.ndarray:
            d = results_map[(k, fam, cand)][1]
            return np.array([d[s] for s in train_subs], dtype=np.float64)

        def _get_out(fam: str, cand: str) -> np.ndarray:
            d = results_map[(k, fam, cand)][2]
            return np.array([d[s] for s in test_subs], dtype=np.float64)

        def _get_br(fam: str, cand: str) -> pd.Series | None:
            d = results_map[(k, fam, cand)][3]
            return pd.Series(d) if d else None

        in_rp, out_rp = _get_in("power", "raw"), _get_out("power", "raw")
        in_rc, out_rc = _get_in("connectivity", "raw"), _get_out("connectivity", "raw")
        in_hp, out_hp = _get_in("power", best_cand["power"]), _get_out("power", best_cand["power"])
        in_hc, out_hc = _get_in("connectivity", best_cand["connectivity"]), _get_out("connectivity", best_cand["connectivity"])

        in_t3p = np.mean([_get_in("power", c) for c in top3_cands["power"]], axis=0)
        out_t3p = np.mean([_get_out("power", c) for c in top3_cands["power"]], axis=0)
        in_t3c = np.mean([_get_in("connectivity", c) for c in top3_cands["connectivity"]], axis=0)
        out_t3c = np.mean([_get_out("connectivity", c) for c in top3_cands["connectivity"]], axis=0)

        lz_in_p = logit(in_t3p)
        mu_p, sd_p = float(np.mean(lz_in_p)), max(float(np.std(lz_in_p)), 1e-6)
        lz_in_c = logit(in_t3c)
        mu_c, sd_c = float(np.mean(lz_in_c)), max(float(np.std(lz_in_c)), 1e-6)
        z_in_p = (lz_in_p - mu_p) / sd_p
        z_in_c = (lz_in_c - mu_c) / sd_c
        z_out_p = (logit(out_t3p) - mu_p) / sd_p
        z_out_c = (logit(out_t3c) - mu_c) / sd_c

        w_stack = fit_nonneg_stacked_logistic(y_tr_sub, z_in_p, z_in_c, l2=1.0)
        meta_weights_records.append(
            {"regime": prefix_label, "outer_fold": k, "intercept": float(w_stack[0]), "w_power": float(w_stack[1]), "w_conn": float(w_stack[2])}
        )
        in_stack = expit(w_stack[0] + w_stack[1] * z_in_p + w_stack[2] * z_in_c)
        out_stack = expit(w_stack[0] + w_stack[1] * z_out_p + w_stack[2] * z_out_c)

        has_br = bridge_rows is not None and len(bridge_rows) > 0 and _get_br("power", "raw") is not None
        br_hp_s = _get_br("power", best_cand["power"]) if has_br else None
        br_hc_s = _get_br("connectivity", best_cand["connectivity"]) if has_br else None
        br_t3p_s = sum(_get_br("power", c) for c in top3_cands["power"]) / 3.0 if has_br else None
        br_t3c_s = sum(_get_br("connectivity", c) for c in top3_cands["connectivity"]) / 3.0 if has_br else None

        in_hp_cal, out_hp_cal, br_hp_cal = fit_fold_platt(
            y_tr_sub, in_hp, out_hp, br_hp_s.to_numpy() if br_hp_s is not None else None
        )
        in_hc_cal, out_hc_cal, br_hc_cal = fit_fold_platt(
            y_tr_sub, in_hc, out_hc, br_hc_s.to_numpy() if br_hc_s is not None else None
        )
        in_heq_cal, out_heq_cal, br_heq_cal = fit_fold_platt(
            y_tr_sub,
            0.5 * (in_hp + in_hc),
            0.5 * (out_hp + out_hc),
            0.5 * (br_hp_s.to_numpy() + br_hc_s.to_numpy()) if has_br else None,
        )
        in_t3eq_cal, out_t3eq_cal, br_t3eq_cal = fit_fold_platt(
            y_tr_sub,
            0.5 * (in_t3p + in_t3c),
            0.5 * (out_t3p + out_t3c),
            0.5 * (br_t3p_s.to_numpy() + br_t3c_s.to_numpy()) if has_br else None,
        )

        in_map = {
            "raw_equal": 0.5 * (in_rp + in_rc),
            "raw_power_only": in_rp,
            "raw_conn_only": in_rc,
            "ecmad_hard_equal": in_heq_cal,
            "ecmad_power_only": in_hp_cal,
            "ecmad_conn_only": in_hc_cal,
            "ecmad_top3_equal": in_t3eq_cal,
            "ecmad_top3_stacked": in_stack,
        }
        out_map = {
            "raw_equal": 0.5 * (out_rp + out_rc),
            "raw_power_only": out_rp,
            "raw_conn_only": out_rc,
            "ecmad_hard_equal": out_heq_cal,
            "ecmad_power_only": out_hp_cal,
            "ecmad_conn_only": out_hc_cal,
            "ecmad_top3_equal": out_t3eq_cal,
            "ecmad_top3_stacked": out_stack,
        }
        for s in strategy_names:
            oof_preds[s].loc[test_subs] = out_map[s]
            oof_thresh[s].append(optimal_threshold(y_tr_sub, in_map[s]))

        if has_br:
            br_rp = _get_br("power", "raw")
            br_rc = _get_br("connectivity", "raw")
            z_br_p = (logit(br_t3p_s.to_numpy()) - mu_p) / sd_p
            z_br_c = (logit(br_t3c_s.to_numpy()) - mu_c) / sd_c
            br_stack = pd.Series(
                expit(w_stack[0] + w_stack[1] * z_br_p + w_stack[2] * z_br_c),
                index=br_t3p_s.index,
            )
            br_map = {
                "raw_equal": 0.5 * (br_rp + br_rc),
                "raw_power_only": br_rp,
                "raw_conn_only": br_rc,
                "ecmad_hard_equal": pd.Series(br_heq_cal, index=br_hp_s.index),
                "ecmad_power_only": pd.Series(br_hp_cal, index=br_hp_s.index),
                "ecmad_conn_only": pd.Series(br_hc_cal, index=br_hc_s.index),
                "ecmad_top3_equal": pd.Series(br_t3eq_cal, index=br_t3p_s.index),
                "ecmad_top3_stacked": br_stack,
            }
            for s in strategy_names:
                bridge_acc[s].append(br_map[s])

    y_vec = sub_df["label"].to_numpy(dtype=int)
    summary_rows = []
    oof_out = sub_df[["participant_id", "label", "bdi_group", "hist_split"]].copy()
    for s in strategy_names:
        p_vec = oof_preds[s].to_numpy(dtype=np.float64)
        oof_out[s] = p_vec
        thr = float(np.median(oof_thresh[s]))
        m = binary_metrics(y_vec, p_vec, threshold=thr)
        m.update(regime=prefix_label, strategy=s)
        summary_rows.append(m)

    # Add raw/combo_0.1/coherent_0.05 direct OOF columns for downstream diagnostics
    for (fam, cand), ser in cand_oof.items():
        oof_out[f"{fam}/{cand}"] = ser.to_numpy(dtype=np.float64)

    paired_rows = []
    for s_a, s_b in (
        ("ecmad_hard_equal", "raw_equal"),
        ("ecmad_top3_equal", "raw_equal"),
        ("ecmad_top3_stacked", "raw_equal"),
        ("ecmad_top3_stacked", "raw_power_only"),
        ("ecmad_power_only", "raw_power_only"),
        ("ecmad_conn_only", "raw_conn_only"),
        ("raw_power_only", "raw_equal"),
    ):
        res = paired_inference_battery(
            y_vec,
            oof_preds[s_a].to_numpy(),
            oof_preds[s_b].to_numpy(),
            n_boot=5000,
            n_perm=5000,
        )
        res.update(regime=prefix_label, model_a=s_a, model_b=s_b)
        paired_rows.append(res)

    # Append bridge predictions if available
    if bridge_rows is not None and len(bridge_rows) > 0 and bridge_acc["raw_equal"]:
        br_subs = sorted(bridge_rows["participant_id"].unique())
        br_meta = bridge_rows[["participant_id", "label", "bdi_group", "hist_split"]].drop_duplicates("participant_id").set_index("participant_id").loc[br_subs].reset_index()
        for s in strategy_names:
            br_meta[s] = pd.concat(bridge_acc[s], axis=1).mean(axis=1).loc[br_subs].to_numpy()
        oof_out = pd.concat([oof_out, br_meta], ignore_index=True)

    sel_df = pd.DataFrame(sel_records)
    meta_df = pd.DataFrame(meta_weights_records)
    sel_df = sel_df.merge(meta_df, on=["regime", "outer_fold"], how="left")
    return pd.DataFrame(summary_rows), pd.DataFrame(paired_rows), oof_out, sel_df


def _run_loocv_prior_audit(
    sub_df: pd.DataFrame, sub_mats: dict[tuple[str, str], np.ndarray], workers: int
) -> pd.DataFrame:
    """106-fold Subject LOOCV comparing uncalibrated vs. prior-odds-calibrated pooled AUROC."""
    y_all = sub_df["label"].to_numpy(dtype=int)
    n = len(y_all)
    cands = candidate_catalog()
    models = [
        ("power", "raw"),
        ("connectivity", "raw"),
        ("power", "combo_0.1"),
        ("connectivity", "coherent_0.05"),
    ]
    preds_raw = {m: np.empty(n, dtype=np.float64) for m in models}
    preds_cal = {m: np.empty(n, dtype=np.float64) for m in models}

    # Fixed models LOOCV (fast)
    for i in range(n):
        tr = np.arange(n) != i
        pi_tr = float(np.mean(y_all[tr]))
        prior_lo = float(np.log(pi_tr / (1.0 - pi_tr)))
        for fam, cand in models:
            X = sub_mats[(fam, cand)]
            m = _fit_xgb(X[tr], y_all[tr])
            p = float(m.predict_proba(X[i : i + 1])[0, 1])
            preds_raw[(fam, cand)][i] = p
            preds_cal[(fam, cand)][i] = float(expit(logit(np.array([p]))[0] - prior_lo))

    # Also build equal ensembles
    ens_raw_base = 0.5 * (preds_raw[("power", "raw")] + preds_raw[("connectivity", "raw")])
    ens_cal_base = 0.5 * (preds_cal[("power", "raw")] + preds_cal[("connectivity", "raw")])
    ens_raw_fix = 0.5 * (preds_raw[("power", "combo_0.1")] + preds_raw[("connectivity", "coherent_0.05")])
    ens_cal_fix = 0.5 * (preds_cal[("power", "combo_0.1")] + preds_cal[("connectivity", "coherent_0.05")])

    rows = []
    named = [
        ("raw_power", preds_raw[("power", "raw")], preds_cal[("power", "raw")]),
        ("raw_conn", preds_raw[("connectivity", "raw")], preds_cal[("connectivity", "raw")]),
        ("raw_equal", ens_raw_base, ens_cal_base),
        ("ecmad_combo01_power", preds_raw[("power", "combo_0.1")], preds_cal[("power", "combo_0.1")]),
        ("ecmad_coh005_conn", preds_raw[("connectivity", "coherent_0.05")], preds_cal[("connectivity", "coherent_0.05")]),
        ("ecmad_fixed_equal", ens_raw_fix, ens_cal_fix),
    ]
    for name, p_u, p_c in named:
        rows.append(
            {
                "model": name,
                "loocv_uncalibrated_auroc": float(roc_auc_score(y_all, p_u)),
                "loocv_priorcal_auroc": float(roc_auc_score(y_all, p_c)),
                "prior_bias_delta": float(roc_auc_score(y_all, p_c) - roc_auc_score(y_all, p_u)),
                "loocv_uncal_brier": float(brier_score_loss(y_all, p_u)),
                "loocv_priorcal_brier": float(brier_score_loss(y_all, p_c)),
            }
        )
    return pd.DataFrame(rows)


def _perm_84_22_worker(args: tuple) -> dict:
    seed, rows, mats, sub_df = args
    with threadpool_limits(limits=1):
        rng = np.random.default_rng(seed)
        subs = sub_df.copy()
        subs["label"] = rng.permutation(subs["label"].to_numpy())
        label_map = subs.set_index("participant_id")["label"].to_dict()
        r_perm = rows.copy()
        r_perm["label"] = r_perm["participant_id"].map(label_map)

        dev_sub = subs[subs["hist_split"] == "development"].sort_values("participant_id").reset_index(drop=True)
        hold_sub = subs[subs["hist_split"] == "holdout"].sort_values("participant_id").reset_index(drop=True)
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        folds = [dev_sub.iloc[v]["participant_id"].tolist() for _, v in skf.split(dev_sub, dev_sub["label"])]

        dev_mask = r_perm["hist_split"].to_numpy() == "development"
        hold_mask = r_perm["hist_split"].to_numpy() == "holdout"
        r_dev = r_perm.loc[dev_mask]
        r_hold = r_perm.loc[hold_mask]
        w_dev = compute_window_weights(r_dev)
        y_dev = r_dev["label"].to_numpy(dtype=int)
        dev_sub_arr = r_dev["participant_id"].to_numpy()

        cands = candidate_catalog()
        selected = {}
        dev_oof_max = {}
        for fam in ("power", "connectivity"):
            scores = {}
            for cand in cands:
                X_d = mats[(fam, cand)][dev_mask]
                oof_p = pd.Series(np.nan, index=dev_sub["participant_id"], dtype=np.float64)
                aucs = []
                for val_subs in folds:
                    vm = np.isin(dev_sub_arr, val_subs)
                    m = _fit_xgb(X_d[~vm], y_dev[~vm], w_dev[~vm])
                    pv = aggregate_probs_to_subject(r_dev.iloc[vm], m.predict_proba(X_d[vm])[:, 1])
                    oof_p.loc[pv.index] = pv
                    yv = dev_sub.set_index("participant_id").loc[pv.index, "label"]
                    aucs.append(float(roc_auc_score(yv, pv)))
                scores[cand] = float(np.mean(aucs))
            selected[fam] = max(cands, key=lambda c: scores[c])
            dev_oof_max[fam] = scores[selected[fam]]

        hold_preds = {}
        for name, fam, cand in (
            ("auto_power", "power", selected["power"]),
            ("auto_conn", "connectivity", selected["connectivity"]),
            ("raw_power", "power", "raw"),
            ("raw_conn", "connectivity", "raw"),
        ):
            m = _fit_xgb(mats[(fam, cand)][dev_mask], y_dev, w_dev)
            hold_preds[name] = aggregate_probs_to_subject(
                r_hold, m.predict_proba(mats[(fam, cand)][hold_mask])[:, 1]
            ).loc[hold_sub["participant_id"]].to_numpy()

        p_auto = 0.5 * (hold_preds["auto_power"] + hold_preds["auto_conn"])
        p_raw = 0.5 * (hold_preds["raw_power"] + hold_preds["raw_conn"])
        yh = hold_sub["label"].to_numpy(dtype=int)
        auc_auto = float(roc_auc_score(yh, p_auto))
        auc_raw = float(roc_auc_score(yh, p_raw))
        return {
            "seed": seed,
            "dev_max_power_auroc": dev_oof_max["power"],
            "dev_max_conn_auroc": dev_oof_max["connectivity"],
            "holdout_auroc_auto": auc_auto,
            "holdout_auroc_raw": auc_raw,
            "holdout_delta_auroc": auc_auto - auc_raw,
        }


def _perm_nested_fixed_worker(args: tuple) -> dict:
    seed, sub_df, sub_mats, outer_splits = args
    with threadpool_limits(limits=1):
        rng = np.random.default_rng(seed)
        y_perm = rng.permutation(sub_df["label"].to_numpy(dtype=int))
        models = [("power", "raw"), ("connectivity", "raw"), ("power", "combo_0.1"), ("connectivity", "coherent_0.05")]
        oof = {m: np.empty(len(y_perm), dtype=np.float64) for m in models}
        for tr_idx, te_idx in outer_splits:
            for m_key in models:
                X = sub_mats[m_key]
                clf = _fit_xgb(X[tr_idx], y_perm[tr_idx])
                oof[m_key][te_idx] = clf.predict_proba(X[te_idx])[:, 1]
        p_raw_eq = 0.5 * (oof[("power", "raw")] + oof[("connectivity", "raw")])
        p_ec_eq = 0.5 * (oof[("power", "combo_0.1")] + oof[("connectivity", "coherent_0.05")])
        return {
            "seed": seed,
            "auroc_raw_power": float(roc_auc_score(y_perm, oof[("power", "raw")])),
            "auroc_raw_equal": float(roc_auc_score(y_perm, p_raw_eq)),
            "auroc_ecmad_power": float(roc_auc_score(y_perm, oof[("power", "combo_0.1")])),
            "auroc_ecmad_equal": float(roc_auc_score(y_perm, p_ec_eq)),
            "delta_equal": float(roc_auc_score(y_perm, p_ec_eq) - roc_auc_score(y_perm, p_raw_eq)),
            "delta_power": float(roc_auc_score(y_perm, oof[("power", "combo_0.1")]) - roc_auc_score(y_perm, oof[("power", "raw")])),
        }


def _perm_nested_select_worker(args: tuple) -> dict:
    seed, sub_df, sub_mats, outer_splits = args
    with threadpool_limits(limits=1):
        rng = np.random.default_rng(seed)
        y_perm = rng.permutation(sub_df["label"].to_numpy(dtype=int))
        cands = candidate_catalog()
        oof_raw_p = np.empty(len(y_perm), dtype=np.float64)
        oof_raw_c = np.empty(len(y_perm), dtype=np.float64)
        oof_sel_p = np.empty(len(y_perm), dtype=np.float64)
        oof_sel_c = np.empty(len(y_perm), dtype=np.float64)
        oof_stack = np.empty(len(y_perm), dtype=np.float64)
        for k, (tr_idx, te_idx) in enumerate(outer_splits):
            skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42 + k)
            y_tr = y_perm[tr_idx]
            in_folds = list(skf.split(tr_idx, y_tr))
            top3 = {}
            in_top3 = {}
            out_top3 = {}
            for fam in ("power", "connectivity"):
                scores = {}
                in_oof_map = {}
                for cand in cands:
                    X = sub_mats[(fam, cand)]
                    p_in = np.empty(len(tr_idx), dtype=np.float64)
                    aucs = []
                    for itr, ival in in_folds:
                        m = _fit_xgb(X[tr_idx[itr]], y_tr[itr])
                        pv = m.predict_proba(X[tr_idx[ival]])[:, 1]
                        p_in[ival] = pv
                        aucs.append(float(roc_auc_score(y_tr[ival], pv)))
                    scores[cand] = float(np.mean(aucs))
                    in_oof_map[cand] = p_in
                ranked = sorted(cands, key=lambda c: -scores[c])
                top3[fam] = ranked[:3]
                in_top3[fam] = np.mean([in_oof_map[c] for c in top3[fam]], axis=0)
                out_c = []
                for c in top3[fam]:
                    X = sub_mats[(fam, c)]
                    m = _fit_xgb(X[tr_idx], y_tr)
                    out_c.append(m.predict_proba(X[te_idx])[:, 1])
                out_top3[fam] = np.mean(out_c, axis=0)
                if fam == "power":
                    oof_sel_p[te_idx] = _fit_xgb(sub_mats[(fam, ranked[0])][tr_idx], y_tr).predict_proba(sub_mats[(fam, ranked[0])][te_idx])[:, 1]
                    oof_raw_p[te_idx] = _fit_xgb(sub_mats[(fam, "raw")][tr_idx], y_tr).predict_proba(sub_mats[(fam, "raw")][te_idx])[:, 1]
                else:
                    oof_sel_c[te_idx] = _fit_xgb(sub_mats[(fam, ranked[0])][tr_idx], y_tr).predict_proba(sub_mats[(fam, ranked[0])][te_idx])[:, 1]
                    oof_raw_c[te_idx] = _fit_xgb(sub_mats[(fam, "raw")][tr_idx], y_tr).predict_proba(sub_mats[(fam, "raw")][te_idx])[:, 1]
            ws = fit_nonneg_stacked_logistic(y_tr, logit(in_top3["power"]), logit(in_top3["connectivity"]), l2=1.0)
            oof_stack[te_idx] = expit(ws[0] + ws[1] * logit(out_top3["power"]) + ws[2] * logit(out_top3["connectivity"]))
        p_raw_eq = 0.5 * (oof_raw_p + oof_raw_c)
        p_sel_eq = 0.5 * (oof_sel_p + oof_sel_c)
        return {
            "seed": seed,
            "auroc_raw_equal": float(roc_auc_score(y_perm, p_raw_eq)),
            "auroc_sel_equal": float(roc_auc_score(y_perm, p_sel_eq)),
            "auroc_top3_stacked": float(roc_auc_score(y_perm, oof_stack)),
            "delta_sel_equal": float(roc_auc_score(y_perm, p_sel_eq) - roc_auc_score(y_perm, p_raw_eq)),
            "delta_stacked": float(roc_auc_score(y_perm, oof_stack) - roc_auc_score(y_perm, p_raw_eq)),
        }


def run_nested_cv_stage(
    subjects_df: pd.DataFrame,
    records_df: pd.DataFrame,
    out_dir: Path,
    workers: int,
    *,
    n_perm_holdout: int = 30,
    n_perm_nested_fixed: int = 300,
    n_perm_nested_select: int = 30,
) -> dict:
    """Experiment 1: 10-Fold Nested CV, 5x5 Repeated CV, Prior-Calibrated LOOCV, and Permutation Tests."""
    print("Running Experiment 1: Full-Cohort Nested CV, LOOCV, & Permutations", flush=True)
    bin_recs = records_df[records_df["is_binary_eligible"]].copy()
    br_recs = records_df[records_df["bdi_group"] == "bridge"].copy()
    cands = candidate_catalog()
    req = [(fam, cand) for fam in ("power", "connectivity") for cand in cands]

    rows, mats = load_regime_bank(bin_recs, out_dir, "whole_20s", req)
    br_rows, br_mats = load_regime_bank(br_recs, out_dir, "whole_20s", req)

    sub_df = (
        rows[["participant_id", "label", "bdi_group", "hist_split"]]
        .drop_duplicates("participant_id")
        .sort_values("participant_id")
        .reset_index(drop=True)
    )
    skf10 = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    outer_splits = list(skf10.split(sub_df, sub_df["label"]))

    # Epoch-level 10-fold Nested CV
    ep_sum, ep_pair, ep_oof, ep_sel = _evaluate_nested_strategies(
        rows, mats, sub_df, outer_splits,
        workers=workers, prefix_label="whole_20s_epoch",
        bridge_rows=br_rows, bridge_mats=br_mats, epoch_level=True,
    )

    # Subject-aggregated feature 10-fold Nested CV
    sub_meta_df, sub_mats = None, {}
    for key in req:
        m_df, arr = aggregate_features_to_subject(rows, mats[key])
        if sub_meta_df is None:
            sub_meta_df = m_df
        sub_mats[key] = arr
    br_meta_df, br_sub_mats = None, {}
    for key in req:
        m_df, arr = aggregate_features_to_subject(br_rows, br_mats[key])
        if br_meta_df is None:
            br_meta_df = m_df
        br_sub_mats[key] = arr

    sa_sum, sa_pair, sa_oof, sa_sel = _evaluate_nested_strategies(
        sub_meta_df, sub_mats, sub_meta_df, outer_splits,
        workers=workers, prefix_label="whole_20s_subj_agg",
        bridge_rows=br_meta_df, bridge_mats=br_sub_mats, epoch_level=False,
    )

    summary_df = pd.concat([ep_sum, sa_sum], ignore_index=True)
    paired_df = pd.concat([ep_pair, sa_pair], ignore_index=True)
    sel_df = pd.concat([ep_sel, sa_sel], ignore_index=True)
    write_csv(out_dir / "tables" / "exp1_nested_cv_summary.csv", summary_df)
    write_csv(out_dir / "tables" / "exp1_nested_cv_paired_tests.csv", paired_df)
    write_csv(out_dir / "tables" / "exp1_selection_frequency.csv", sel_df)
    write_csv(out_dir / "tables" / "exp1_epoch_oof_predictions.csv", ep_oof)
    write_csv(out_dir / "tables" / "exp1_subj_agg_oof_predictions.csv", sa_oof)

    # 5x5 Repeated Nested CV on subj_agg (fast, quantifies split variance)
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    rep_rows = []
    all_rep_splits = list(rskf.split(sub_meta_df, sub_meta_df["label"]))
    for rep in range(5):
        splits_5 = all_rep_splits[rep * 5 : (rep + 1) * 5]
        r_sum, _, _, _ = _evaluate_nested_strategies(
            sub_meta_df, sub_mats, sub_meta_df, splits_5,
            workers=workers, prefix_label=f"repeat_{rep}", epoch_level=False,
        )
        r_sum["repeat"] = rep
        rep_rows.append(r_sum)
    rep_df = pd.concat(rep_rows, ignore_index=True)
    write_csv(out_dir / "tables" / "exp1_repeated_nested_cv.csv", rep_df)

    # LOOCV prior-shift audit (reuse if already computed)
    loocv_path = out_dir / "tables" / "exp1_loocv_prior_bias_comparison.csv"
    if loocv_path.exists():
        loocv_df = pd.read_csv(loocv_path)
    else:
        loocv_df = _run_loocv_prior_audit(sub_meta_df, sub_mats, workers)
        write_csv(loocv_path, loocv_df)

    # Label Permutation Tests (reuse completed raw permutation CSVs if already computed)
    perm_records = []
    if n_perm_holdout > 0:
        ph_path = out_dir / "tables" / "exp1_perm_holdout_84_22.csv"
        if ph_path.exists():
            df_h = pd.read_csv(ph_path)
        else:
            tasks_h = [(1000 + i, rows, mats, sub_df) for i in range(n_perm_holdout)]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                res_h = list(pool.map(_perm_84_22_worker, tasks_h))
            df_h = pd.DataFrame(res_h)
            write_csv(ph_path, df_h)
        n_h = len(df_h)
        perm_records.append(
            {
                "protocol": "holdout_84_22_full_selection",
                "n_perm": n_h,
                "obs_auto_auroc": 0.7291666666666666,
                "obs_raw_auroc": 0.6666666666666667,
                "obs_delta": 0.0625,
                "null_mean_auto": float(df_h["holdout_auroc_auto"].mean()),
                "null_mean_raw": float(df_h["holdout_auroc_raw"].mean()),
                "null_mean_delta": float(df_h["holdout_delta_auroc"].mean()),
                "null_dev_selection_optimism_power": float(df_h["dev_max_power_auroc"].mean() - 0.5),
                "null_dev_selection_optimism_conn": float(df_h["dev_max_conn_auroc"].mean() - 0.5),
                "p_perm_auto": float((np.sum(df_h["holdout_auroc_auto"] >= 0.7291666666666666 - 1e-12) + 1) / (n_h + 1)),
                "p_perm_raw": float((np.sum(df_h["holdout_auroc_raw"] >= 0.6666666666666667 - 1e-12) + 1) / (n_h + 1)),
                "p_perm_delta_two_sided": float((np.sum(np.abs(df_h["holdout_delta_auroc"]) >= 0.0625 - 1e-12) + 1) / (n_h + 1)),
            }
        )

    if n_perm_nested_fixed > 0:
        nf_path = out_dir / "tables" / "exp1_perm_nested10_fixed.csv"
        if nf_path.exists():
            df_nf = pd.read_csv(nf_path)
        else:
            tasks_nf = [(2000 + i, sub_meta_df, sub_mats, outer_splits) for i in range(n_perm_nested_fixed)]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                res_nf = list(pool.map(_perm_nested_fixed_worker, tasks_nf))
            df_nf = pd.DataFrame(res_nf)
            write_csv(nf_path, df_nf)
        n_nf = len(df_nf)
        obs_rp = float(sa_sum.loc[sa_sum["strategy"] == "raw_power_only", "auroc"].iloc[0])
        obs_re = float(sa_sum.loc[sa_sum["strategy"] == "raw_equal", "auroc"].iloc[0])
        sa_oof_bin = sa_oof[sa_oof["label"].isin([0, 1])].reset_index(drop=True)
        y_sa = sa_oof_bin["label"].to_numpy(dtype=int)
        obs_ec_p = float(roc_auc_score(y_sa, sa_oof_bin["power/combo_0.1"]))
        obs_ec_e = float(roc_auc_score(y_sa, 0.5 * (sa_oof_bin["power/combo_0.1"] + sa_oof_bin["connectivity/coherent_0.05"])))
        perm_records.append(
            {
                "protocol": "nested10_subj_agg_fixed",
                "n_perm": n_nf,
                "obs_auto_auroc": obs_ec_e,
                "obs_raw_auroc": obs_re,
                "obs_delta": obs_ec_e - obs_re,
                "null_mean_auto": float(df_nf["auroc_ecmad_equal"].mean()),
                "null_mean_raw": float(df_nf["auroc_raw_equal"].mean()),
                "null_mean_delta": float(df_nf["delta_equal"].mean()),
                "p_perm_auto": float((np.sum(df_nf["auroc_ecmad_equal"] >= obs_ec_e - 1e-12) + 1) / (n_nf + 1)),
                "p_perm_raw": float((np.sum(df_nf["auroc_raw_equal"] >= obs_re - 1e-12) + 1) / (n_nf + 1)),
                "p_perm_ecmad_power": float((np.sum(df_nf["auroc_ecmad_power"] >= obs_ec_p - 1e-12) + 1) / (n_nf + 1)),
                "p_perm_raw_power": float((np.sum(df_nf["auroc_raw_power"] >= obs_rp - 1e-12) + 1) / (n_nf + 1)),
                "p_perm_delta_two_sided": float((np.sum(np.abs(df_nf["delta_equal"]) >= abs(obs_ec_e - obs_re) - 1e-12) + 1) / (n_nf + 1)),
            }
        )

    if n_perm_nested_select > 0:
        ns_path = out_dir / "tables" / "exp1_perm_nested10_full_select.csv"
        if ns_path.exists():
            df_ns = pd.read_csv(ns_path)
        else:
            tasks_ns = [(3000 + i, sub_meta_df, sub_mats, outer_splits) for i in range(n_perm_nested_select)]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                res_ns = list(pool.map(_perm_nested_select_worker, tasks_ns))
            df_ns = pd.DataFrame(res_ns)
            write_csv(ns_path, df_ns)
        n_ns = len(df_ns)
        obs_re = float(sa_sum.loc[sa_sum["strategy"] == "raw_equal", "auroc"].iloc[0])
        obs_se = float(sa_sum.loc[sa_sum["strategy"] == "ecmad_hard_equal", "auroc"].iloc[0])
        obs_st = float(sa_sum.loc[sa_sum["strategy"] == "ecmad_top3_stacked", "auroc"].iloc[0])
        perm_records.append(
            {
                "protocol": "nested10_subj_agg_full_select",
                "n_perm": n_ns,
                "obs_auto_auroc": obs_st,
                "obs_raw_auroc": obs_re,
                "obs_delta": obs_st - obs_re,
                "null_mean_auto": float(df_ns["auroc_top3_stacked"].mean()),
                "null_mean_sel_equal": float(df_ns["auroc_sel_equal"].mean()),
                "null_mean_raw": float(df_ns["auroc_raw_equal"].mean()),
                "null_mean_delta": float(df_ns["delta_stacked"].mean()),
                "p_perm_auto": float((np.sum(df_ns["auroc_top3_stacked"] >= obs_st - 1e-12) + 1) / (n_ns + 1)),
                "p_perm_sel_equal": float((np.sum(df_ns["auroc_sel_equal"] >= obs_se - 1e-12) + 1) / (n_ns + 1)),
                "p_perm_raw": float((np.sum(df_ns["auroc_raw_equal"] >= obs_re - 1e-12) + 1) / (n_ns + 1)),
                "p_perm_delta_two_sided": float((np.sum(np.abs(df_ns["delta_stacked"]) >= abs(obs_st - obs_re) - 1e-12) + 1) / (n_ns + 1)),
            }
        )

    write_csv(out_dir / "tables" / "exp1_permutation_summary.csv", pd.DataFrame(perm_records))
    return {"summary": summary_df, "loocv": loocv_df, "perm": perm_records}


def run_state_run_stage(
    subjects_df: pd.DataFrame,
    records_df: pd.DataFrame,
    out_dir: Path,
    workers: int,
) -> dict:
    """Experiment 2: Physiological State (EC vs EO vs Reactivity) & Run-01 vs Run-02 Disentanglement."""
    print("Running Experiment 2: Eye-State & Run Quality Disentanglement", flush=True)
    bin_recs = records_df[records_df["is_binary_eligible"]].copy()
    br_recs = records_df[records_df["bdi_group"] == "bridge"].copy()
    cands = candidate_catalog()
    req = [(fam, cand) for fam in ("power", "connectivity") for cand in cands]

    regimes = [
        ("whole_20s_run1", "whole_20s", 1),
        ("whole_20s_run2", "whole_20s", 2),
        ("pure_ec_10s_all", "ec_10s", None),
        ("pure_ec_10s_run1", "ec_10s", 1),
        ("pure_eo_10s_all", "eo_10s", None),
        ("pure_eo_10s_run1", "eo_10s", 1),
    ]
    all_summaries, all_paired = [], []
    saved_oofs = {}
    ckpt_dir = out_dir / "tables" / "_ckpt_state"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for label_name, reg, run_f in regimes:
        ep_tag = f"{label_name}_epoch"
        sa_tag = f"{label_name}_subj_agg"
        ep_files = (ckpt_dir / f"{ep_tag}_sum.csv", ckpt_dir / f"{ep_tag}_pair.csv", ckpt_dir / f"{ep_tag}_oof.csv")
        sa_files = (ckpt_dir / f"{sa_tag}_sum.csv", ckpt_dir / f"{sa_tag}_pair.csv", ckpt_dir / f"{sa_tag}_oof.csv")
        if all(p.exists() for p in (*ep_files, *sa_files)):
            print(f"  State/Run regime (cached): {label_name}", flush=True)
            all_summaries.extend([pd.read_csv(ep_files[0]), pd.read_csv(sa_files[0])])
            all_paired.extend([pd.read_csv(ep_files[1]), pd.read_csv(sa_files[1])])
            saved_oofs[ep_tag] = pd.read_csv(ep_files[2])
            saved_oofs[sa_tag] = pd.read_csv(sa_files[2])
            continue
        print(f"  State/Run regime: {label_name}", flush=True)
        rows, mats = load_regime_bank(bin_recs, out_dir, reg, req, run_filter=run_f)
        br_rows, br_mats = load_regime_bank(br_recs, out_dir, reg, req, run_filter=run_f)
        sub_df = (
            rows[["participant_id", "label", "bdi_group", "hist_split"]]
            .drop_duplicates("participant_id")
            .sort_values("participant_id")
            .reset_index(drop=True)
        )
        skf10 = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        outer_splits = list(skf10.split(sub_df, sub_df["label"]))

        ep_sum, ep_pair, ep_oof, _ = _evaluate_nested_strategies(
            rows, mats, sub_df, outer_splits,
            workers=workers, prefix_label=ep_tag,
            bridge_rows=br_rows, bridge_mats=br_mats, epoch_level=True,
        )
        write_csv(ep_files[0], ep_sum)
        write_csv(ep_files[1], ep_pair)
        write_csv(ep_files[2], ep_oof)
        all_summaries.append(ep_sum)
        all_paired.append(ep_pair)
        saved_oofs[ep_tag] = ep_oof

        # Subject-aggregated version too
        sub_meta_df, sub_mats = None, {}
        for key in req:
            m_df, arr = aggregate_features_to_subject(rows, mats[key])
            if sub_meta_df is None:
                sub_meta_df = m_df
            sub_mats[key] = arr
        br_meta_df, br_sub_mats = None, {}
        if len(br_rows) > 0:
            for key in req:
                m_df, arr = aggregate_features_to_subject(br_rows, br_mats[key])
                if br_meta_df is None:
                    br_meta_df = m_df
                br_sub_mats[key] = arr
        sa_sum, sa_pair, sa_oof, _ = _evaluate_nested_strategies(
            sub_meta_df, sub_mats, sub_meta_df, outer_splits,
            workers=workers, prefix_label=sa_tag,
            bridge_rows=br_meta_df, bridge_mats=br_sub_mats if br_meta_df is not None else None,
            epoch_level=False,
        )
        write_csv(sa_files[0], sa_sum)
        write_csv(sa_files[1], sa_pair)
        write_csv(sa_files[2], sa_oof)
        all_summaries.append(sa_sum)
        all_paired.append(sa_pair)
        saved_oofs[sa_tag] = sa_oof

    # EC + EO + (EC - EO) Berger reactivity models (all runs and run-01) at subject-aggregated level
    for tag, run_f in (("ec_eo_reactivity_all", None), ("ec_eo_reactivity_run1", 1)):
        r_ec, m_ec = load_regime_bank(bin_recs, out_dir, "ec_10s", req, run_filter=run_f)
        r_eo, m_eo = load_regime_bank(bin_recs, out_dir, "eo_10s", req, run_filter=run_f)
        common_subs = sorted(set(r_ec["participant_id"]) & set(r_eo["participant_id"]))
        r_ec = r_ec[r_ec["participant_id"].isin(common_subs)]
        r_eo = r_eo[r_eo["participant_id"].isin(common_subs)]
        sub_meta_df, react_mats = None, {}
        for key in req:
            m_df_ec, arr_ec = aggregate_features_to_subject(r_ec, m_ec[key])
            _, arr_eo = aggregate_features_to_subject(r_eo, m_eo[key])
            if sub_meta_df is None:
                sub_meta_df = m_df_ec
            react_mats[key] = np.concatenate([arr_ec, arr_eo, arr_ec - arr_eo], axis=1)
        skf10 = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        outer_splits = list(skf10.split(sub_meta_df, sub_meta_df["label"]))
        rs, rp, ro, _ = _evaluate_nested_strategies(
            sub_meta_df, react_mats, sub_meta_df, outer_splits,
            workers=workers, prefix_label=tag, epoch_level=False,
        )
        all_summaries.append(rs)
        all_paired.append(rp)
        saved_oofs[tag] = ro

    # Also copy pure_ec_10s_all and pure_ec_10s_run1 OOF predictions for Experiments 3 & 4
    write_csv(out_dir / "tables" / "exp2_pure_ec_all_epoch_oof.csv", saved_oofs["pure_ec_10s_all_epoch"])
    write_csv(out_dir / "tables" / "exp2_pure_ec_run1_epoch_oof.csv", saved_oofs["pure_ec_10s_run1_epoch"])
    write_csv(out_dir / "tables" / "exp2_pure_ec_all_subj_agg_oof.csv", saved_oofs["pure_ec_10s_all_subj_agg"])
    write_csv(out_dir / "tables" / "exp2_pure_eo_all_epoch_oof.csv", saved_oofs["pure_eo_10s_all_epoch"])

    sum_df = pd.concat(all_summaries, ignore_index=True)
    pair_df = pd.concat(all_paired, ignore_index=True)
    write_csv(out_dir / "tables" / "exp2_state_run_comparison.csv", sum_df)
    write_csv(out_dir / "tables" / "exp2_state_run_paired_tests.csv", pair_df)
    return {"summary": sum_df, "paired": pair_df}


def run_phenotype_stage(
    subjects_df: pd.DataFrame,
    records_df: pd.DataFrame,
    cache_audit_df: pd.DataFrame,
    out_dir: Path,
) -> dict:
    """Experiment 3: Full N=121 Dose-Response, Continuous BDI/Subscale Regression, SCID Dissection, & Subgroups."""
    print("Running Experiment 3: Continuous Phenotype, Bridge Cohort (N=121), SCID, & Subgroups", flush=True)
    # 1. Load OOF + Bridge predictions for whole_20s_epoch and pure_ec_10s_all_epoch
    oof_whole = pd.read_csv(out_dir / "tables" / "exp1_epoch_oof_predictions.csv")
    oof_ec = pd.read_csv(out_dir / "tables" / "exp2_pure_ec_all_epoch_oof.csv")
    art_sub = cache_audit_df.groupby("participant_id")["whole_rejection_rate"].mean().rename("artifact_rejection_rate")

    valid_sub = subjects_df[subjects_df["bdi_group"].isin(["low", "bridge", "high"])].copy()
    valid_sub = valid_sub.merge(art_sub, on="participant_id", how="left")

    dose_rows = []
    ols_rows = []
    scid_rows = []
    subgroup_rows = []

    for reg_name, oof_df in (("whole_20s", oof_whole), ("pure_ec_10s", oof_ec)):
        merged = valid_sub.merge(
            oof_df[["participant_id", "raw_equal", "raw_power_only", "ecmad_hard_equal", "ecmad_power_only", "ecmad_top3_stacked"]],
            on="participant_id",
            how="inner",
        )
        merged["ord_group"] = merged["bdi_group"].map({"low": 0, "bridge": 1, "high": 2})

        for model_col in ("raw_equal", "raw_power_only", "ecmad_hard_equal", "ecmad_power_only", "ecmad_top3_stacked"):
            p = merged[model_col].to_numpy(dtype=np.float64)
            bdi = merged["BDI"].to_numpy(dtype=np.float64)
            ord_g = merged["ord_group"].to_numpy(dtype=int)
            trend = cuzick_trend_test(p, ord_g)
            rho_all, p_rho_all = stats.spearmanr(p, bdi)
            r_all, p_r_all = stats.pearsonr(p, bdi)

            high_m = merged["bdi_group"] == "high"
            rho_high, p_rho_high = stats.spearmanr(p[high_m], bdi[high_m])
            stai_r, stai_p = stats.spearmanr(p, merged["STAI"])
            hamd_m = merged["HamD"].notna()
            hamd_r, hamd_p = stats.spearmanr(p[hamd_m], merged.loc[hamd_m, "HamD"]) if hamd_m.sum() >= 5 else (np.nan, np.nan)

            p_low = p[ord_g == 0]
            p_br = p[ord_g == 1]
            p_hi = p[ord_g == 2]
            _, p_br_vs_low = stats.mannwhitneyu(p_br, p_low, alternative="two-sided")
            _, p_hi_vs_br = stats.mannwhitneyu(p_hi, p_br, alternative="two-sided")

            dose_rows.append(
                {
                    "regime": reg_name,
                    "model": model_col,
                    "n_total": len(merged),
                    "mean_low": float(np.mean(p_low)),
                    "mean_bridge": float(np.mean(p_br)),
                    "mean_high": float(np.mean(p_hi)),
                    "cuzick_z": trend["z"],
                    "cuzick_p": trend["p_two_sided"],
                    "mwu_bridge_vs_low_p": float(p_br_vs_low),
                    "mwu_high_vs_bridge_p": float(p_hi_vs_br),
                    "spearman_bdi_n121": float(rho_all),
                    "spearman_bdi_n121_p": float(p_rho_all),
                    "pearson_bdi_n121": float(r_all),
                    "pearson_bdi_n121_p": float(p_r_all),
                    "spearman_within_high_bdi": float(rho_high),
                    "spearman_within_high_p": float(p_rho_high),
                    "spearman_stai": float(stai_r),
                    "spearman_stai_p": float(stai_p),
                    "spearman_hamd": float(hamd_r),
                    "spearman_hamd_p": float(hamd_p),
                }
            )

            # OLS BDI ~ pred*10 + age + sex (+ binary_group on N=106)
            sub_comp = merged.dropna(subset=["age", "sex"]).copy()
            for scope, df_s, extra in (
                ("full_N120_age_sex", sub_comp, []),
                ("binary_N105_age_sex_group", sub_comp[sub_comp["label"].isin([0, 1])], ["label"]),
            ):
                cols = [np.ones(len(df_s)), df_s[model_col].to_numpy() * 10.0, df_s["age"].to_numpy() - df_s["age"].mean(), (df_s["sex"] == 2).astype(float).to_numpy()]
                if extra:
                    cols.append(df_s["label"].to_numpy(dtype=float))
                X_ols = np.column_stack(cols)
                y_bdi = df_s["BDI"].to_numpy(dtype=np.float64)
                beta, _, _, _ = np.linalg.lstsq(X_ols, y_bdi, rcond=None)
                resid = y_bdi - X_ols @ beta
                dof = len(y_bdi) - X_ols.shape[1]
                s2 = np.sum(resid**2) / dof
                cov = s2 * np.linalg.pinv(X_ols.T @ X_ols)
                se = float(np.sqrt(cov[1, 1]))
                t_val = float(beta[1] / se)
                ols_rows.append(
                    {
                        "regime": reg_name,
                        "model": model_col,
                        "scope": scope,
                        "n": len(df_s),
                        "beta_per_0_1_prob": float(beta[1]),
                        "se": se,
                        "p": float(2.0 * stats.t.sf(abs(t_val), dof)),
                    }
                )

            # SCID clinical ground-truth subsets vs Healthy (BDI <= 13, n=76)
            healthy = merged["bdi_group"] == "low"
            scid_subsets = [
                ("all_high_bdi_ge20", merged["bdi_group"] == "high"),
                ("scid_current_mdd_binary_only", (merged["SCID"] == "Current MDD") & (merged["bdi_group"] == "high")),
                ("scid_current_mdd_full_n121", merged["SCID"] == "Current MDD"),
                ("scid_any_lifetime_mdd_full", merged["SCID"].isin(["Current MDD", "Past MDD"])),
                ("scid_past_mdd_remitted", merged["SCID"] == "Past MDD"),
                ("scid_confirmed_non_mdd_high_bdi", (merged["SCID"] == "Do not meet criterion for current or past MDD") & (merged["bdi_group"] == "high")),
            ]
            for sname, pos_mask in scid_subsets:
                sel_m = healthy | pos_mask
                ys = np.where(pos_mask[sel_m], 1, 0)
                ps = merged.loc[sel_m, model_col].to_numpy(dtype=np.float64)
                n_pos = int(np.sum(ys))
                if n_pos < 2:
                    continue
                scid_rows.append(
                    {
                        "regime": reg_name,
                        "model": model_col,
                        "scid_target": sname,
                        "n_healthy": int(np.sum(ys == 0)),
                        "n_target": n_pos,
                        "auroc": float(roc_auc_score(ys, ps)),
                        "auprc": float(average_precision_score(ys, ps)),
                        "mwu_p": float(stats.mannwhitneyu(ps[ys == 1], ps[ys == 0], alternative="two-sided").pvalue),
                    }
                )

        # Pre-specified subgroup & interaction tests on N=106 binary cohort
        bin_m = merged[merged["label"].isin([0, 1])].copy()
        y_bin = bin_m["label"].to_numpy(dtype=int)
        stai_med = float(bin_m["STAI"].median())
        art_med = float(bin_m["artifact_rejection_rate"].median())
        subgroups = [
            ("sex", "female", bin_m["sex"] == 1),
            ("sex", "male", bin_m["sex"] == 2),
            ("stai", f"low_le_{stai_med:.0f}", bin_m["STAI"] <= stai_med),
            ("stai", f"high_gt_{stai_med:.0f}", bin_m["STAI"] > stai_med),
            ("artifact_rate", "low_clean", bin_m["artifact_rejection_rate"] <= art_med),
            ("artifact_rate", "high_noisy", bin_m["artifact_rejection_rate"] > art_med),
        ]
        # Interaction p-values for ecmad_top3_stacked vs raw_equal across factors
        for factor_name, factor_bin in (
            ("sex_male", (bin_m["sex"] == 2).astype(float).to_numpy()),
            ("stai_high", (bin_m["STAI"] > stai_med).astype(float).to_numpy()),
            ("artifact_high", (bin_m["artifact_rejection_rate"] > art_med).astype(float).to_numpy()),
        ):
            for m_col in ("raw_equal", "raw_power_only", "ecmad_power_only", "ecmad_top3_stacked"):
                z_m = logit(bin_m[m_col].to_numpy())
                z_m = (z_m - z_m.mean()) / (z_m.std() or 1.0)
                X0 = np.column_stack([np.ones(len(y_bin)), z_m, factor_bin])
                X1 = np.column_stack([X0, z_m * factor_bin])
                _, ll0 = fit_logistic_irls(X0, y_bin)
                _, ll1 = fit_logistic_irls(X1, y_bin)
                g2_int = max(0.0, 2.0 * (ll1 - ll0))
                p_int = float(stats.chi2.sf(g2_int, 1))
                for fname, gname, mask in subgroups:
                    if not (
                        (factor_name == "sex_male" and fname == "sex")
                        or (factor_name == "stai_high" and fname == "stai")
                        or (factor_name == "artifact_high" and fname == "artifact_rate")
                    ):
                        continue
                    ym = y_bin[mask]
                    pm = bin_m.loc[mask, m_col].to_numpy()
                    subgroup_rows.append(
                        {
                            "regime": reg_name,
                            "factor": fname,
                            "subgroup": gname,
                            "model": m_col,
                            "n": int(len(ym)),
                            "positives": int(np.sum(ym)),
                            "auroc": float(roc_auc_score(ym, pm)),
                            "auprc": float(average_precision_score(ym, pm)),
                            "interaction_p_raw": p_int,
                        }
                    )

    # Multiple testing correction for subgroup interactions
    sub_res_df = pd.DataFrame(subgroup_rows)
    if not sub_res_df.empty:
        sub_res_df["interaction_p_bh_fdr"] = bh_fdr(sub_res_df["interaction_p_raw"].to_numpy())
        sub_res_df["interaction_p_holm"] = holm_adjust(sub_res_df["interaction_p_raw"].to_numpy())

    # 2. Direct Continuous Regression (N=121) for BDI, BDI_Anh, BDI_Mel via 10-fold CV RidgeCV
    bin_all_recs = records_df[records_df["bdi_group"].isin(["low", "bridge", "high"])].copy()
    reg_targets = ["BDI", "BDI_Anh", "BDI_Mel"]
    cont_rows = []
    for reg in ("whole_20s", "ec_10s"):
        r_reg, m_reg = load_regime_bank(
            bin_all_recs,
            out_dir,
            reg,
            [("power", "raw"), ("connectivity", "raw"), ("power", "combo_0.1"), ("connectivity", "coherent_0.05")],
        )
        m_df, x_rp = aggregate_features_to_subject(r_reg, m_reg[("power", "raw")])
        _, x_rc = aggregate_features_to_subject(r_reg, m_reg[("connectivity", "raw")])
        _, x_ecp = aggregate_features_to_subject(r_reg, m_reg[("power", "combo_0.1")])
        _, x_ecc = aggregate_features_to_subject(r_reg, m_reg[("connectivity", "coherent_0.05")])
        m_df = m_df.merge(valid_sub[["participant_id", "BDI", "BDI_Anh", "BDI_Mel"]], on="participant_id", how="left")

        feat_sets = {
            "raw_power": np.nan_to_num(x_rp, nan=0.0),
            "raw_power_conn": np.nan_to_num(np.concatenate([x_rp, x_rc], axis=1), nan=0.0),
            "ecmad_combo01_power": np.nan_to_num(x_ecp, nan=0.0),
            "ecmad_combo01_plus_coh005": np.nan_to_num(np.concatenate([x_ecp, x_ecc], axis=1), nan=0.0),
        }
        skf_c = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        c_splits = list(skf_c.split(m_df, m_df["bdi_group"]))
        for target in reg_targets:
            y_t = m_df[target].to_numpy(dtype=np.float64)
            for fname, Xf in feat_sets.items():
                oof_y = np.empty_like(y_t)
                for tr, te in c_splits:
                    sc = StandardScaler().fit(Xf[tr])
                    ridge = RidgeCV(alphas=np.logspace(-1, 4, 21)).fit(sc.transform(Xf[tr]), y_t[tr])
                    oof_y[te] = ridge.predict(sc.transform(Xf[te]))
                rho, pr = stats.spearmanr(oof_y, y_t)
                rp, pp = stats.pearsonr(oof_y, y_t)
                mae = float(np.mean(np.abs(oof_y - y_t)))
                r2 = float(1.0 - np.sum((y_t - oof_y) ** 2) / np.sum((y_t - y_t.mean()) ** 2))
                cont_rows.append(
                    {
                        "regime": reg,
                        "target": target,
                        "features": fname,
                        "n": len(y_t),
                        "spearman_rho": float(rho),
                        "spearman_p": float(pr),
                        "pearson_r": float(rp),
                        "pearson_p": float(pp),
                        "r2_oof": r2,
                        "mae_oof": mae,
                    }
                )

    dose_df = pd.DataFrame(dose_rows)
    ols_df = pd.DataFrame(ols_rows)
    scid_df = pd.DataFrame(scid_rows)
    cont_df = pd.DataFrame(cont_rows)
    write_csv(out_dir / "tables" / "exp3_dose_response_n121.csv", dose_df)
    write_csv(out_dir / "tables" / "exp3_bdi_ols_regressions.csv", ols_df)
    write_csv(out_dir / "tables" / "exp3_scid_dissection.csv", scid_df)
    write_csv(out_dir / "tables" / "exp3_subgroups_interactions.csv", sub_res_df)
    write_csv(out_dir / "tables" / "exp3_continuous_ridge_n121.csv", cont_df)
    return {"dose": dose_df, "scid": scid_df, "cont": cont_df, "subgroups": sub_res_df}


def run_confounders_stage(
    subjects_df: pd.DataFrame,
    records_df: pd.DataFrame,
    cache_audit_df: pd.DataFrame,
    out_dir: Path,
) -> dict:
    """Experiment 4: Route A1 (covariates in XGB), Route A2 (fold-local residualization), Route B (LR/IDI/NRI)."""
    print("Running Experiment 4: Explicit Confounder Control (Routes A1, A2, & B)", flush=True)
    bin_recs = records_df[records_df["is_binary_eligible"]].copy()
    sub_cov_stats = (
        cache_audit_df[cache_audit_df["label"].isin([0, 1])]
        .groupby("participant_id")
        .agg(
            artifact_rejection_rate=("whole_rejection_rate", "mean"),
            ec_window_share=("whole_mean_ec_frac", "mean"),
            n_accepted_windows=("whole_accepted_windows", "sum"),
        )
        .reset_index()
    )
    bin_sub = subjects_df[subjects_df["is_binary_eligible"]].merge(sub_cov_stats, on="participant_id", how="left")
    bin_sub = bin_sub.sort_values("participant_id").reset_index(drop=True)
    bin_sub["sex_male"] = (bin_sub["sex"] == 2).astype(float)

    # Bivariate confounder audit
    oof_whole = pd.read_csv(out_dir / "tables" / "exp1_epoch_oof_predictions.csv")
    oof_ec = pd.read_csv(out_dir / "tables" / "exp2_pure_ec_all_epoch_oof.csv")
    audit_m = bin_sub.merge(
        oof_whole[["participant_id", "raw_equal", "ecmad_top3_stacked"]], on="participant_id", how="inner"
    )
    y_bin = audit_m["label"].to_numpy(dtype=int)
    cov_audit_rows = []
    for col in ("sex_male", "age", "Original_ID", "artifact_rejection_rate", "ec_window_share", "n_accepted_windows", "STAI"):
        v = audit_m[col].to_numpy(dtype=np.float64)
        ok = np.isfinite(v)
        r_y, p_y = stats.spearmanr(v[ok], y_bin[ok])
        r_raw, p_raw = stats.spearmanr(v[ok], audit_m.loc[ok, "raw_equal"])
        r_ec, p_ec = stats.spearmanr(v[ok], audit_m.loc[ok, "ecmad_top3_stacked"])
        cov_audit_rows.append(
            {
                "covariate": col,
                "n_valid": int(np.sum(ok)),
                "mean_healthy": float(np.mean(v[ok & (y_bin == 0)])),
                "mean_high_bdi": float(np.mean(v[ok & (y_bin == 1)])),
                "auroc_alone": float(roc_auc_score(y_bin[ok], v[ok])),
                "spearman_with_label": float(r_y),
                "p_with_label": float(p_y),
                "spearman_with_raw": float(r_raw),
                "spearman_with_ecmad": float(r_ec),
            }
        )
    write_csv(out_dir / "tables" / "exp4_confounder_audit.csv", pd.DataFrame(cov_audit_rows))

    # Load subject-aggregated features for whole_20s and ec_10s
    tech_cols = ["sex_male", "age", "Original_ID", "artifact_rejection_rate", "ec_window_share"]
    all_cols = tech_cols + ["STAI"]
    route_a_rows = []
    route_b_rows = []

    skf10 = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    outer_splits = list(skf10.split(bin_sub, y_bin))

    for reg_name, oof_df in (("whole_20s", oof_whole), ("ec_10s", oof_ec)):
        r_reg, m_reg = load_regime_bank(
            bin_recs,
            out_dir,
            reg_name,
            [("power", "raw"), ("connectivity", "raw"), ("power", "combo_0.1"), ("connectivity", "coherent_0.05")],
        )
        m_df, x_rp = aggregate_features_to_subject(r_reg, m_reg[("power", "raw")])
        _, x_rc = aggregate_features_to_subject(r_reg, m_reg[("connectivity", "raw")])
        _, x_ecp = aggregate_features_to_subject(r_reg, m_reg[("power", "combo_0.1")])
        _, x_ecc = aggregate_features_to_subject(r_reg, m_reg[("connectivity", "coherent_0.05")])
        assert m_df["participant_id"].tolist() == bin_sub["participant_id"].tolist()

        x_raw_both = np.concatenate([x_rp, x_rc], axis=1)
        x_ecmad_both = np.concatenate([x_ecp, x_ecc], axis=1)

        # Route A1 & A2 under TechCov vs TechCov+STAI
        for cov_set_name, cols in (("TechCov", tech_cols), ("TechCov_plus_STAI", all_cols)):
            C_raw = bin_sub[cols].to_numpy(dtype=np.float64)
            oof_cov_only = np.empty(len(y_bin), dtype=np.float64)
            oof_raw_cov = np.empty(len(y_bin), dtype=np.float64)
            oof_ec_cov = np.empty(len(y_bin), dtype=np.float64)
            oof_raw_res = np.empty(len(y_bin), dtype=np.float64)
            oof_ec_res = np.empty(len(y_bin), dtype=np.float64)
            oof_ecp_res = np.empty(len(y_bin), dtype=np.float64)
            oof_rp_res = np.empty(len(y_bin), dtype=np.float64)

            for tr, te in outer_splits:
                # Fold-local median imputation + standardization
                C_tr, C_te = C_raw[tr].copy(), C_raw[te].copy()
                for j in range(C_tr.shape[1]):
                    med = float(np.nanmedian(C_tr[:, j]))
                    C_tr[np.isnan(C_tr[:, j]), j] = med
                    C_te[np.isnan(C_te[:, j]), j] = med
                sc_c = StandardScaler().fit(C_tr)
                C_tr_s, C_te_s = sc_c.transform(C_tr), sc_c.transform(C_te)

                # Route A1: covariates included directly in XGBoost
                oof_cov_only[te] = _fit_xgb(C_tr_s, y_bin[tr]).predict_proba(C_te_s)[:, 1]
                oof_raw_cov[te] = _fit_xgb(np.hstack([x_raw_both[tr], C_tr_s]), y_bin[tr]).predict_proba(np.hstack([x_raw_both[te], C_te_s]))[:, 1]
                oof_ec_cov[te] = _fit_xgb(np.hstack([x_ecmad_both[tr], C_tr_s]), y_bin[tr]).predict_proba(np.hstack([x_ecmad_both[te], C_te_s]))[:, 1]

                # Route A2: fold-local OLS residualization
                D_tr = np.column_stack([np.ones(len(tr)), C_tr_s])
                D_te = np.column_stack([np.ones(len(te)), C_te_s])

                def _resid_fit(X_mat: np.ndarray) -> np.ndarray:
                    X_clean = np.nan_to_num(X_mat, nan=0.0)
                    B = np.linalg.lstsq(D_tr, X_clean[tr], rcond=None)[0]
                    R_tr = X_clean[tr] - D_tr @ B
                    R_te = X_clean[te] - D_te @ B
                    return _fit_xgb(R_tr, y_bin[tr]).predict_proba(R_te)[:, 1]

                oof_raw_res[te] = _resid_fit(x_raw_both)
                oof_ec_res[te] = _resid_fit(x_ecmad_both)
                oof_rp_res[te] = _resid_fit(x_rp)
                oof_ecp_res[te] = _resid_fit(x_ecp)

            for mname, pv in (
                (f"A1_{cov_set_name}_Only", oof_cov_only),
                (f"A1_Raw+{cov_set_name}", oof_raw_cov),
                (f"A1_ECMAD+{cov_set_name}", oof_ec_cov),
                (f"A2_Resid({cov_set_name})_RawBoth", oof_raw_res),
                (f"A2_Resid({cov_set_name})_ECMADBoth", oof_ec_res),
                (f"A2_Resid({cov_set_name})_RawPower", oof_rp_res),
                (f"A2_Resid({cov_set_name})_ECMADPower", oof_ecp_res),
            ):
                bm = binary_metrics(y_bin, pv, threshold=0.5)
                bm.update(regime=reg_name, cov_set=cov_set_name, method=mname)
                route_a_rows.append(bm)

        # Route B: Incremental value & reclassification on epoch-level OOF predictions
        # Impute the 1 missing age using cohort median solely for evaluation-stage covariate matrix C
        C_eval = bin_sub[tech_cols].copy()
        C_eval["age"] = C_eval["age"].fillna(C_eval["age"].median())
        oof_m = bin_sub[["participant_id"]].merge(oof_df, on="participant_id", how="inner")
        for comp_name, col_base, col_new in (
            ("ecmad_top3_stacked_vs_raw_equal", "raw_equal", "ecmad_top3_stacked"),
            ("ecmad_hard_equal_vs_raw_equal", "raw_equal", "ecmad_hard_equal"),
            ("ecmad_power_vs_raw_power", "raw_power_only", "ecmad_power_only"),
        ):
            rb = incremental_value_and_reclassification(
                y_bin,
                oof_m[col_base].to_numpy(dtype=np.float64),
                oof_m[col_new].to_numpy(dtype=np.float64),
                C_eval.to_numpy(dtype=np.float64),
                n_perm=2000,
                n_boot=2000,
            )
            rb.update(regime=reg_name, comparison=comp_name)
            route_b_rows.append(rb)

    ra_df = pd.DataFrame(route_a_rows)
    rb_df = pd.DataFrame(route_b_rows)
    write_csv(out_dir / "tables" / "exp4_route_a_covariate_and_resid.csv", ra_df)
    write_csv(out_dir / "tables" / "exp4_route_b_incremental_value.csv", rb_df)
    return {"route_a": ra_df, "route_b": rb_df}


def _ablation_fit_worker(args: tuple) -> tuple:
    k, name, X_tr, y_tr, w_tr, X_te, rows_te, test_subs, kind = args
    with threadpool_limits(limits=1):
        m = _fit_xgb(X_tr, y_tr, w_tr)
        p = m.predict_proba(X_te)[:, 1]
        if kind == "epoch":
            s = aggregate_probs_to_subject(rows_te, p).loc[test_subs].to_dict()
        else:
            s = pd.Series(p, index=rows_te["participant_id"].to_numpy()).loc[test_subs].to_dict()
    return k, name, s


def run_ablation_shap_stage(
    subjects_df: pd.DataFrame,
    records_df: pd.DataFrame,
    cache_audit_df: pd.DataFrame,
    out_dir: Path,
    workers: int,
) -> dict:
    """Experiment 5: Dimensionality/Random-Split Ablations, 7-Phase Curves, & 10-Fold TreeSHAP Stability."""
    import shap

    print("Running Experiment 5: Ablations, Phase Response Curves, & TreeSHAP Stability", flush=True)
    bin_recs = records_df[records_df["is_binary_eligible"]].copy()
    cands = candidate_catalog()
    req = [("power", c) for c in cands] + [("connectivity", c) for c in cands] + [("power", "rand_ortho_combo")]
    rows, mats = load_regime_bank(bin_recs, out_dir, "whole_20s", req)

    sub_df = (
        rows[["participant_id", "label", "bdi_group", "hist_split"]]
        .drop_duplicates("participant_id")
        .sort_values("participant_id")
        .reset_index(drop=True)
    )
    y_sub = sub_df["label"].to_numpy(dtype=int)
    skf10 = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    outer_splits = list(skf10.split(sub_df, y_sub))
    sub_arr = rows["participant_id"].to_numpy()
    y_rows = rows["label"].to_numpy(dtype=int)
    w_rows = compute_window_weights(rows)

    # 1. Dimensionality & Physics Controls (Power family, 10-fold CV, epoch-level)
    rng = np.random.default_rng(2026)
    X_raw_190 = mats[("power", "raw")]
    X_dup_380 = np.concatenate([X_raw_190, X_raw_190], axis=1)
    X_gauss_380 = np.concatenate([X_raw_190, rng.normal(size=X_raw_190.shape).astype(np.float32)], axis=1)
    X_rand_ortho_380 = mats[("power", "rand_ortho_combo")]
    X_spec01_190 = mats[("power", "specific_0.1")]
    X_coh01_190 = mats[("power", "coherent_0.1")]
    X_combo01_380 = mats[("power", "combo_0.1")]

    # Build fold-safe subject-permuted extra 190d inside each outer training fold
    ablation_tasks = []
    for k, (tr_idx, te_idx) in enumerate(outer_splits):
        train_subs = sub_df.iloc[tr_idx]["participant_id"].tolist()
        test_subs = sub_df.iloc[te_idx]["participant_id"].tolist()
        tr_m = np.isin(sub_arr, train_subs)
        te_m = np.isin(sub_arr, test_subs)
        rows_te = rows.loc[te_m]

        # Permuted noise bank: pair each training window with a random other subject's raw window
        perm_idx_tr = rng.permutation(np.sum(tr_m))
        perm_idx_te = rng.permutation(np.sum(te_m))
        X_sperm_tr = np.concatenate([X_raw_190[tr_m], X_raw_190[tr_m][perm_idx_tr]], axis=1)
        X_sperm_te = np.concatenate([X_raw_190[te_m], X_raw_190[te_m][perm_idx_te]], axis=1)

        fixed_mats = {
            "raw_190": (X_raw_190[tr_m], X_raw_190[te_m]),
            "raw_dup_380": (X_dup_380[tr_m], X_dup_380[te_m]),
            "raw_gauss_noise_380": (X_gauss_380[tr_m], X_gauss_380[te_m]),
            "raw_subj_perm_380": (X_sperm_tr, X_sperm_te),
            "rand_ortho_combo_380": (X_rand_ortho_380[tr_m], X_rand_ortho_380[te_m]),
            "ecmad_specific_0.1_190": (X_spec01_190[tr_m], X_spec01_190[te_m]),
            "ecmad_coherent_0.1_190": (X_coh01_190[tr_m], X_coh01_190[te_m]),
            "ecmad_combo_0.1_380": (X_combo01_380[tr_m], X_combo01_380[te_m]),
        }
        for name, (xt, xe) in fixed_mats.items():
            ablation_tasks.append((k, name, xt, y_rows[tr_m], w_rows[tr_m], xe, rows_te, test_subs, "epoch"))

    oof_abl = {name: pd.Series(np.nan, index=sub_df["participant_id"], dtype=np.float64) for name in fixed_mats}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, name, pred_dict in pool.map(_ablation_fit_worker, ablation_tasks):
            oof_abl[name].loc[list(pred_dict.keys())] = pd.Series(pred_dict)

    abl_rows = []
    p_raw190 = oof_abl["raw_190"].to_numpy()
    for name, ser in oof_abl.items():
        pv = ser.to_numpy()
        bm = binary_metrics(y_sub, pv, threshold=0.5)
        dl = delong_paired_test(y_sub, pv, p_raw190) if name != "raw_190" else {"delta_auroc": 0.0, "p_delong": 1.0}
        bm.update(ablation=name, delta_vs_raw190=dl["delta_auroc"], delong_p_vs_raw190=dl["p_delong"])
        abl_rows.append(bm)
    abl_df = pd.DataFrame(abl_rows)
    write_csv(out_dir / "tables" / "exp5_ablation_controls.csv", abl_df)

    # 2. 7-Phase Response Curves across whole_20s, pure_ec_10s, and pure_eo_10s
    phase_rows = []
    for reg_tag, oof_file in (
        ("whole_20s", out_dir / "tables" / "exp1_epoch_oof_predictions.csv"),
        ("pure_ec_10s", out_dir / "tables" / "exp2_pure_ec_all_epoch_oof.csv"),
        ("pure_eo_10s", out_dir / "tables" / "exp2_pure_eo_all_epoch_oof.csv"),
    ):
        df_o = pd.read_csv(oof_file)
        df_o = df_o[df_o["label"].isin([0, 1])]
        yo = df_o["label"].to_numpy(dtype=int)
        for fam in ("power", "connectivity"):
            for cand in cands:
                col = f"{fam}/{cand}"
                if col not in df_o.columns:
                    continue
                pv = df_o[col].to_numpy(dtype=np.float64)
                branch = "raw" if cand == "raw" else cand.split("_")[0]
                phase = "raw" if cand == "raw" else cand.split("_")[1]
                phase_rows.append(
                    {
                        "regime": reg_tag,
                        "family": fam,
                        "branch": branch,
                        "phase": phase,
                        "candidate": cand,
                        "auroc": float(roc_auc_score(yo, pv)),
                        "auprc": float(average_precision_score(yo, pv)),
                    }
                )
    phase_df = pd.DataFrame(phase_rows)
    write_csv(out_dir / "tables" / "exp5_phase_response_curves.csv", phase_df)

    # 3. 10-Fold TreeSHAP & Cross-Fold Feature Stability
    p_names_190 = feature_names("power")
    c_names_80 = feature_names("connectivity")
    combo_p_names = [f"coherent/{n}" for n in p_names_190] + [f"specific/{n}" for n in p_names_190]

    # Attach TechCov for covariate SHAP share audit
    sub_cov_stats = (
        cache_audit_df[cache_audit_df["label"].isin([0, 1])]
        .groupby("participant_id")
        .agg(
            artifact_rejection_rate=("whole_rejection_rate", "mean"),
            ec_window_share=("whole_mean_ec_frac", "mean"),
        )
        .reset_index()
    )
    bin_sub_cov = subjects_df[subjects_df["is_binary_eligible"]].merge(sub_cov_stats, on="participant_id", how="left").sort_values("participant_id").reset_index(drop=True)
    bin_sub_cov["sex_male"] = (bin_sub_cov["sex"] == 2).astype(float)
    tech_cols = ["sex_male", "age", "Original_ID", "artifact_rejection_rate", "ec_window_share"]

    _, x_ecp_sub = aggregate_features_to_subject(rows, X_combo01_380)
    _, x_raw_sub = aggregate_features_to_subject(rows, X_raw_190)

    def _compute_shap_stability(X_mat: np.ndarray, names_list: list[str], model_label: str, *, epoch_level: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
        fold_imp = []
        fold_signed = []
        for k, (tr_idx, te_idx) in enumerate(outer_splits):
            if epoch_level:
                tr_subs = sub_df.iloc[tr_idx]["participant_id"].tolist()
                te_subs = sub_df.iloc[te_idx]["participant_id"].tolist()
                tr_m = np.isin(sub_arr, tr_subs)
                te_m = np.isin(sub_arr, te_subs)
                clf = _fit_xgb(X_mat[tr_m], y_rows[tr_m], w_rows[tr_m])
                X_eval = X_mat[te_m]
            else:
                clf = _fit_xgb(X_mat[tr_idx], y_sub[tr_idx])
                X_eval = X_mat[te_idx]
            expl = shap.TreeExplainer(clf)
            sv = np.asarray(expl.shap_values(X_eval), dtype=np.float64)
            fold_imp.append(np.mean(np.abs(sv), axis=0))
            fold_signed.append(np.mean(sv, axis=0))
        M = np.vstack(fold_imp)  # (10, D)
        mean_imp = np.mean(M, axis=0)
        sd_imp = np.std(M, axis=0, ddof=1)
        # Pairwise fold stability
        rhos, cosines, jaccards = [], [], []
        top_sets = [set(np.argsort(M[i])[-15:]) for i in range(len(M))]
        for i in range(len(M)):
            for j in range(i + 1, len(M)):
                rhos.append(float(stats.spearmanr(M[i], M[j]).statistic))
                denom = np.linalg.norm(M[i]) * np.linalg.norm(M[j])
                cosines.append(float(np.dot(M[i], M[j]) / denom) if denom > 0 else 0.0)
                jaccards.append(float(len(top_sets[i] & top_sets[j]) / len(top_sets[i] | top_sets[j])))

        feat_df = pd.DataFrame(
            {
                "model": model_label,
                "feature": names_list,
                "mean_abs_shap": mean_imp,
                "sd_abs_shap": sd_imp,
                "mean_signed_shap": np.mean(np.vstack(fold_signed), axis=0),
                "n_folds_top15": [sum(idx in ts for ts in top_sets) for idx in range(len(names_list))],
            }
        ).sort_values("mean_abs_shap", ascending=False)
        stab_df = pd.DataFrame(
            [
                {
                    "model": model_label,
                    "n_features": len(names_list),
                    "mean_pairwise_spearman": float(np.mean(rhos)),
                    "mean_pairwise_cosine": float(np.mean(cosines)),
                    "mean_top15_jaccard": float(np.mean(jaccards)),
                    "total_mean_abs_shap": float(np.sum(mean_imp)),
                }
            ]
        )
        return feat_df, stab_df

    f1, s1 = _compute_shap_stability(X_raw_190, p_names_190, "raw_power_190_epoch", epoch_level=True)
    f2, s2 = _compute_shap_stability(X_combo01_380, combo_p_names, "ecmad_combo0.1_380_epoch", epoch_level=True)
    f3, s3 = _compute_shap_stability(mats[("connectivity", "coherent_0.05")], c_names_80, "ecmad_coh0.05_conn80_epoch", epoch_level=True)

    # Also SHAP for ECMAD + TechCov at subject level to prove covariates don't hijack prediction
    C_full = bin_sub_cov[tech_cols].copy()
    C_full["age"] = C_full["age"].fillna(C_full["age"].median())
    X_ec_cov = np.hstack([x_ecp_sub, StandardScaler().fit_transform(C_full)])
    f4, s4 = _compute_shap_stability(X_ec_cov, combo_p_names + [f"cov/{c}" for c in tech_cols], "ecmad_combo0.1_plus_techcov_subj", epoch_level=False)

    shap_feat_df = pd.concat([f1, f2, f3, f4], ignore_index=True)
    shap_stab_df = pd.concat([s1, s2, s3, s4], ignore_index=True)

    # Summarize band/branch/region attributions for ecmad_combo0.1_380_epoch
    def _parse_band(feat: str) -> str:
        for b in ("delta", "theta", "alpha", "beta", "gamma"):
            if f"_{b}_" in feat or feat.endswith(f"_{b}"):
                return b
        return "other"

    def _parse_branch(feat: str) -> str:
        if feat.startswith("coherent/"):
            return "coherent"
        if feat.startswith("specific/"):
            return "specific"
        if feat.startswith("cov/"):
            return "covariate"
        return "raw"

    shap_feat_df["branch"] = shap_feat_df["feature"].map(_parse_branch)
    shap_feat_df["band"] = shap_feat_df["feature"].map(_parse_band)

    branch_summary = (
        shap_feat_df.groupby(["model", "branch"])["mean_abs_shap"]
        .sum()
        .reset_index()
    )
    branch_summary["share"] = branch_summary["mean_abs_shap"] / branch_summary.groupby("model")["mean_abs_shap"].transform("sum")

    band_summary = (
        shap_feat_df.groupby(["model", "branch", "band"])["mean_abs_shap"]
        .sum()
        .reset_index()
    )
    band_summary["share_within_model"] = band_summary["mean_abs_shap"] / band_summary.groupby("model")["mean_abs_shap"].transform("sum")

    write_csv(out_dir / "tables" / "exp5_shap_top_features.csv", shap_feat_df.groupby("model").head(25))
    write_csv(out_dir / "tables" / "exp5_shap_stability.csv", shap_stab_df)
    write_csv(out_dir / "tables" / "exp5_shap_branch_shares.csv", branch_summary)
    write_csv(out_dir / "tables" / "exp5_shap_band_shares.csv", band_summary)
    return {"ablation": abl_df, "phase": phase_df, "shap_stability": shap_stab_df, "branch_shares": branch_summary}
