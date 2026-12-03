"""Subject-level metrics, DeLong/placement tests, Bayesian bootstrap, and incremental value."""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def clip_probs(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = clip_probs(p, eps=eps)
    return np.log(pc / (1.0 - pc))


def expit(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def fit_logistic_irls(
    X: np.ndarray, y: np.ndarray, l2: float = 1e-8, max_iter: int = 100
) -> tuple[np.ndarray, float]:
    """Fit logistic regression with intercept already included in X; return (beta, loglik)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    beta = np.zeros(X.shape[1], dtype=np.float64)
    reg = np.eye(X.shape[1], dtype=np.float64) * l2
    reg[0, 0] = 0.0  # Do not penalize intercept
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30.0, 30.0)
        mu = expit(eta)
        w = np.maximum(mu * (1.0 - mu), 1e-12)
        grad = X.T @ (mu - y) + reg @ beta
        hess = (X.T * w) @ X + reg
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hess, grad, rcond=None)[0]
        beta_next = beta - step
        if np.max(np.abs(step)) < 1e-9:
            beta = beta_next
            break
        beta = beta_next
    mu = clip_probs(expit(np.clip(X @ beta, -30.0, 30.0)), eps=1e-12)
    ll = float(np.sum(y * np.log(mu) + (1.0 - y) * np.log(1.0 - mu)))
    return beta, ll


def calibrate_platt(
    y: np.ndarray, p: np.ndarray, *, return_params: bool = False
) -> np.ndarray | tuple[np.ndarray, float, float]:
    """Fit unpenalized logistic calibration y ~ a + b * logit(p)."""
    lp = logit(p)
    X = np.column_stack([np.ones(len(lp)), lp])
    beta, _ = fit_logistic_irls(X, y, l2=1e-6)
    p_cal = expit(X @ beta)
    if return_params:
        return p_cal, float(beta[0]), float(beta[1])
    return p_cal


def murphy_brier_decomposition(
    y: np.ndarray, p: np.ndarray, n_bins: int | None = 10
) -> dict[str, float]:
    """Exact Murphy (1973) decomposition: Brier_binned == Reliability - Resolution + Uncertainty."""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    n = len(y)
    y_bar = float(np.mean(y))
    uncertainty = y_bar * (1.0 - y_bar)
    raw_brier = float(np.mean((p - y) ** 2))

    if n_bins is None:
        _, inv = np.unique(p, return_inverse=True)
        bin_ids = inv
    else:
        edges = np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1))
        edges = np.unique(edges)
        if len(edges) <= 2:
            bin_ids = np.zeros(n, dtype=int)
        else:
            bin_ids = np.digitize(p, edges[1:-1], right=True)

    reliability = 0.0
    resolution = 0.0
    p_binned = np.empty_like(p)
    for b in np.unique(bin_ids):
        mask = bin_ids == b
        nk = float(np.sum(mask))
        pk = float(np.mean(p[mask]))
        yk = float(np.mean(y[mask]))
        p_binned[mask] = pk
        reliability += (nk / n) * (pk - yk) ** 2
        resolution += (nk / n) * (yk - y_bar) ** 2

    brier_binned = float(np.mean((p_binned - y) ** 2))
    bss = 1.0 - raw_brier / uncertainty if uncertainty > 0 else 0.0
    return {
        "brier": raw_brier,
        "brier_binned": brier_binned,
        "reliability": float(reliability),
        "resolution": float(resolution),
        "uncertainty": float(uncertainty),
        "bss": float(bss),
    }


def binary_metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict[str, float | int]:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=np.float64)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()
    pc = clip_probs(p, eps=1e-6)
    logloss = float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))
    murphy = murphy_brier_decomposition(y, p, n_bins=10)
    _, cal_int, cal_slope = calibrate_platt(y, p, return_params=True)
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    return {
        "n": int(len(y)),
        "positives": int(np.sum(y)),
        "auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
        "auprc": float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
        "brier": float(brier_score_loss(y, p)),
        "brier_reliability": murphy["reliability"],
        "brier_resolution": murphy["resolution"],
        "brier_uncertainty": murphy["uncertainty"],
        "bss": murphy["bss"],
        "logloss": logloss,
        "cal_intercept": cal_int,
        "cal_slope": cal_slope,
        "threshold": float(threshold),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "ppv": float(ppv),
        "npv": float(npv),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def delong_placements(y: np.ndarray, p: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Compute AUROC, V10 (cases), V01 (controls), and subject-aligned placement vector."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=np.float64)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    diff = p[pos][:, None] - p[neg][None, :]
    psi = (diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)
    v10 = psi.mean(axis=1)
    v01 = psi.mean(axis=0)
    auc = float(v10.mean())
    aligned = np.empty(len(y), dtype=np.float64)
    aligned[pos] = v10
    aligned[neg] = v01
    return auc, v10, v01, aligned


def delong_paired_test(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> dict[str, float]:
    """Exact DeLong paired test for AUROC(p_a) - AUROC(p_b)."""
    auc_a, v10_a, v01_a, _ = delong_placements(y, p_a)
    auc_b, v10_b, v01_b, _ = delong_placements(y, p_b)
    n1, n0 = len(v10_a), len(v01_a)
    v10 = np.vstack([v10_a, v10_b])
    v01 = np.vstack([v01_a, v01_b])
    s10 = np.cov(v10, ddof=1) if n1 > 1 else np.zeros((2, 2))
    s01 = np.cov(v01, ddof=1) if n0 > 1 else np.zeros((2, 2))
    cov = s10 / n1 + s01 / n0
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    var = max(var, 0.0)
    se = float(np.sqrt(var))
    delta = auc_a - auc_b
    if se > 1e-12:
        z = delta / se
        p_val = float(2.0 * stats.norm.sf(abs(z)))
    else:
        z = 0.0
        p_val = 1.0
    return {
        "auroc_a": auc_a,
        "auroc_b": auc_b,
        "delta_auroc": delta,
        "se_delong": se,
        "ci95_low": float(delta - 1.959963984540054 * se),
        "ci95_high": float(delta + 1.959963984540054 * se),
        "z_delong": float(z),
        "p_delong": p_val,
    }


def _safe_wilcoxon(diff: np.ndarray) -> tuple[float, float]:
    nz = diff[np.abs(diff) > 1e-15]
    if len(nz) < 1:
        return 0.0, 1.0
    res = stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
    return float(res.statistic), float(res.pvalue)


def placement_wilcoxon_vs_raw_wilcoxon(
    y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray
) -> dict[str, float]:
    """Compare calibration-invariant placement Wilcoxon vs. raw signed probability Wilcoxon."""
    y = np.asarray(y, dtype=int)
    p_a = np.asarray(p_a, dtype=np.float64)
    p_b = np.asarray(p_b, dtype=np.float64)

    _, _, _, pl_a = delong_placements(y, p_a)
    _, _, _, pl_b = delong_placements(y, p_b)
    pl_diff = pl_a - pl_b
    w_pl_stat, w_pl_p = _safe_wilcoxon(pl_diff)

    pa_cal = clip_probs(calibrate_platt(y, p_a))
    pb_cal = clip_probs(calibrate_platt(y, p_b))
    ll_a = -(y * np.log(pa_cal) + (1.0 - y) * np.log(1.0 - pa_cal))
    ll_b = -(y * np.log(pb_cal) + (1.0 - y) * np.log(1.0 - pb_cal))
    ll_gain = ll_b - ll_a  # positive means A has lower calibrated log-loss
    w_ll_stat, w_ll_p = _safe_wilcoxon(ll_gain)

    brier_gain = (p_b - y) ** 2 - (p_a - y) ** 2
    w_br_stat, w_br_p = _safe_wilcoxon(brier_gain)

    # Flawed Q&A Sec. 5 test: class-signed raw probability difference (p_a - p_b) * (2y - 1)
    raw_signed_diff = (p_a - p_b) * (2 * y - 1)
    w_raw_stat, w_raw_p = _safe_wilcoxon(raw_signed_diff)

    # Constant 0.5 counterexample against p_b to expose prevalence-shift fallacy
    const_signed_diff = (0.5 - p_b) * (2 * y - 1)
    w_const_stat, w_const_p = _safe_wilcoxon(const_signed_diff)

    sd_pl = float(np.std(pl_diff, ddof=1))
    sd_ll = float(np.std(ll_gain, ddof=1))
    return {
        "wilcoxon_placement_stat": w_pl_stat,
        "wilcoxon_placement_p": w_pl_p,
        "cohen_dz_placement": float(np.mean(pl_diff) / sd_pl) if sd_pl > 0 else 0.0,
        "wilcoxon_cal_logloss_stat": w_ll_stat,
        "wilcoxon_cal_logloss_p": w_ll_p,
        "cohen_dz_cal_logloss": float(np.mean(ll_gain) / sd_ll) if sd_ll > 0 else 0.0,
        "wilcoxon_brier_stat": w_br_stat,
        "wilcoxon_brier_p": w_br_p,
        "wilcoxon_raw_signed_prob_stat": w_raw_stat,
        "wilcoxon_raw_signed_prob_p": w_raw_p,
        "wilcoxon_const05_vs_b_stat": w_const_stat,
        "wilcoxon_const05_vs_b_p": w_const_p,
    }


def _weighted_auroc(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    pos = y == 1
    neg = y == 0
    diff = p[pos][:, None] - p[neg][None, :]
    psi = (diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)
    wt = w[pos][:, None] * w[neg][None, :]
    return float(np.sum(wt * psi) / np.sum(wt))


def _fast_auroc(y: np.ndarray, p: np.ndarray) -> float:
    pos = y == 1
    neg = y == 0
    diff = p[pos][:, None] - p[neg][None, :]
    return float(((diff > 0) + 0.5 * (diff == 0)).mean())


def _fast_auprc(y: np.ndarray, p: np.ndarray) -> float:
    return float(average_precision_score(y, p))


def between_class_effects(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    pos = p[y == 1]
    neg = p[y == 0]
    n1, n0 = len(pos), len(neg)
    pooled_sd = np.sqrt(((n1 - 1) * np.var(pos, ddof=1) + (n0 - 1) * np.var(neg, ddof=1)) / (n1 + n0 - 2))
    cohen_d = float((np.mean(pos) - np.mean(neg)) / pooled_sd) if pooled_sd > 0 else 0.0
    auc = _fast_auroc(y, p)
    cliffs_delta = 2.0 * auc - 1.0
    return {"cohen_d": cohen_d, "cliffs_delta": cliffs_delta}


def paired_inference_battery(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    *,
    n_boot: int = 10000,
    n_perm: int = 10000,
    rope: float = 0.02,
    seed: int = 42,
) -> dict[str, float]:
    """Comprehensive subject-level paired comparison of model A against baseline B."""
    y = np.asarray(y, dtype=int)
    p_a = np.asarray(p_a, dtype=np.float64)
    p_b = np.asarray(p_b, dtype=np.float64)
    rng = np.random.default_rng(seed)

    delong = delong_paired_test(y, p_a, p_b)
    wilc = placement_wilcoxon_vs_raw_wilcoxon(y, p_a, p_b)
    eff_a = between_class_effects(y, p_a)
    eff_b = between_class_effects(y, p_b)

    delta_auroc_obs = _fast_auroc(y, p_a) - _fast_auroc(y, p_b)
    delta_auprc_obs = _fast_auprc(y, p_a) - _fast_auprc(y, p_b)
    delta_brier_obs = float(brier_score_loss(y, p_a) - brier_score_loss(y, p_b))
    pa_c, pb_c = clip_probs(p_a), clip_probs(p_b)
    ll_a = -np.mean(y * np.log(pa_c) + (1.0 - y) * np.log(1.0 - pa_c))
    ll_b = -np.mean(y * np.log(pb_c) + (1.0 - y) * np.log(1.0 - pb_c))
    delta_logloss_obs = float(ll_a - ll_b)

    # Stratified paired bootstrap
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    idx_pos = rng.choice(pos, size=(n_boot, len(pos)), replace=True)
    idx_neg = rng.choice(neg, size=(n_boot, len(neg)), replace=True)
    diff_a = p_a[idx_pos][:, :, None] - p_a[idx_neg][:, None, :]
    diff_b = p_b[idx_pos][:, :, None] - p_b[idx_neg][:, None, :]
    boot_auc_a = ((diff_a > 0) + 0.5 * (diff_a == 0)).mean(axis=(1, 2))
    boot_auc_b = ((diff_b > 0) + 0.5 * (diff_b == 0)).mean(axis=(1, 2))
    boot_d_auc = boot_auc_a - boot_auc_b

    all_idx = np.concatenate([idx_pos, idx_neg], axis=1)
    y_boot = np.concatenate([np.ones(len(pos), dtype=int), np.zeros(len(neg), dtype=int)])
    boot_d_ap = np.empty(n_boot, dtype=np.float64)
    boot_d_br = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        ii = all_idx[b]
        boot_d_ap[b] = _fast_auprc(y_boot, p_a[ii]) - _fast_auprc(y_boot, p_b[ii])
        boot_d_br[b] = brier_score_loss(y_boot, p_a[ii]) - brier_score_loss(y_boot, p_b[ii])

    # Within-subject model-swap randomization test (H0: predictions of A and B are exchangeable)
    swaps = rng.random((n_perm, len(y))) < 0.5
    swap_d_auc = np.empty(n_perm, dtype=np.float64)
    swap_d_ap = np.empty(n_perm, dtype=np.float64)
    swap_d_br = np.empty(n_perm, dtype=np.float64)
    for m in range(n_perm):
        sw = swaps[m]
        pa_s = np.where(sw, p_b, p_a)
        pb_s = np.where(sw, p_a, p_b)
        swap_d_auc[m] = _fast_auroc(y, pa_s) - _fast_auroc(y, pb_s)
        swap_d_ap[m] = _fast_auprc(y, pa_s) - _fast_auprc(y, pb_s)
        swap_d_br[m] = brier_score_loss(y, pa_s) - brier_score_loss(y, pb_s)

    p_swap_auc = float((np.sum(np.abs(swap_d_auc) >= abs(delta_auroc_obs) - 1e-12) + 1) / (n_perm + 1))
    p_swap_ap = float((np.sum(np.abs(swap_d_ap) >= abs(delta_auprc_obs) - 1e-12) + 1) / (n_perm + 1))
    p_swap_br = float((np.sum(np.abs(swap_d_br) >= abs(delta_brier_obs) - 1e-12) + 1) / (n_perm + 1))

    # Stratified Dirichlet Bayesian Bootstrap (Rubin 1981)
    w_pos = rng.dirichlet(np.ones(len(pos)), size=n_boot)
    w_neg = rng.dirichlet(np.ones(len(neg)), size=n_boot)
    psi_a = ((p_a[pos][:, None] - p_a[neg][None, :]) > 0).astype(np.float64) + 0.5 * (
        (p_a[pos][:, None] - p_a[neg][None, :]) == 0
    ).astype(np.float64)
    psi_b = ((p_b[pos][:, None] - p_b[neg][None, :]) > 0).astype(np.float64) + 0.5 * (
        (p_b[pos][:, None] - p_b[neg][None, :]) == 0
    ).astype(np.float64)
    bayes_auc_a = np.einsum("bi,ij,bj->b", w_pos, psi_a, w_neg)
    bayes_auc_b = np.einsum("bi,ij,bj->b", w_pos, psi_b, w_neg)
    bayes_d_auc = bayes_auc_a - bayes_auc_b

    return {
        "auroc_a": delong["auroc_a"],
        "auroc_b": delong["auroc_b"],
        "delta_auroc": delta_auroc_obs,
        "boot_delta_auroc_ci95_low": float(np.quantile(boot_d_auc, 0.025)),
        "boot_delta_auroc_ci95_high": float(np.quantile(boot_d_auc, 0.975)),
        "boot_auroc_a_ci95_low": float(np.quantile(boot_auc_a, 0.025)),
        "boot_auroc_a_ci95_high": float(np.quantile(boot_auc_a, 0.975)),
        "boot_auroc_b_ci95_low": float(np.quantile(boot_auc_b, 0.025)),
        "boot_auroc_b_ci95_high": float(np.quantile(boot_auc_b, 0.975)),
        "delong_se": delong["se_delong"],
        "delong_p": delong["p_delong"],
        "swap_p_auroc": p_swap_auc,
        "auprc_a": _fast_auprc(y, p_a),
        "auprc_b": _fast_auprc(y, p_b),
        "delta_auprc": delta_auprc_obs,
        "boot_delta_auprc_ci95_low": float(np.quantile(boot_d_ap, 0.025)),
        "boot_delta_auprc_ci95_high": float(np.quantile(boot_d_ap, 0.975)),
        "swap_p_auprc": p_swap_ap,
        "delta_brier": delta_brier_obs,
        "boot_delta_brier_ci95_low": float(np.quantile(boot_d_br, 0.025)),
        "boot_delta_brier_ci95_high": float(np.quantile(boot_d_br, 0.975)),
        "swap_p_brier": p_swap_br,
        "delta_logloss": delta_logloss_obs,
        "cohen_d_a": eff_a["cohen_d"],
        "cohen_d_b": eff_b["cohen_d"],
        "cliffs_delta_a": eff_a["cliffs_delta"],
        "cliffs_delta_b": eff_b["cliffs_delta"],
        "bayes_prob_gt_0": float(np.mean(bayes_d_auc > 0.0)),
        "bayes_prob_gt_rope": float(np.mean(bayes_d_auc > rope)),
        "bayes_prob_in_rope": float(np.mean(np.abs(bayes_d_auc) <= rope)),
        "bayes_prob_lt_neg_rope": float(np.mean(bayes_d_auc < -rope)),
        "bayes_ci95_low": float(np.quantile(bayes_d_auc, 0.025)),
        "bayes_ci95_high": float(np.quantile(bayes_d_auc, 0.975)),
        **wilc,
    }


def _idi_and_nri(y: np.ndarray, p_old: np.ndarray, p_new: np.ndarray) -> dict[str, float]:
    """Pencina IDI and continuous NRI with asymptotic z-stats."""
    events = y == 1
    nonevents = y == 0
    diff_ev = p_new[events] - p_old[events]
    diff_ne = p_new[nonevents] - p_old[nonevents]

    idi = float(np.mean(diff_ev) - np.mean(diff_ne))
    se_idi = float(np.sqrt(np.var(diff_ev, ddof=1) / len(diff_ev) + np.var(diff_ne, ddof=1) / len(diff_ne)))
    z_idi = idi / se_idi if se_idi > 1e-12 else 0.0
    p_idi_asymp = float(2.0 * stats.norm.sf(abs(z_idi)))

    nri_ev = float(np.mean(diff_ev > 0) - np.mean(diff_ev < 0))
    nri_ne = float(np.mean(diff_ne < 0) - np.mean(diff_ne > 0))
    nri = nri_ev + nri_ne
    var_ev = (np.mean(diff_ev > 0) + np.mean(diff_ev < 0) - nri_ev**2) / len(diff_ev)
    var_ne = (np.mean(diff_ne < 0) + np.mean(diff_ne > 0) - nri_ne**2) / len(diff_ne)
    se_nri = float(np.sqrt(max(var_ev + var_ne, 0.0)))
    z_nri = nri / se_nri if se_nri > 1e-12 else 0.0
    p_nri_asymp = float(2.0 * stats.norm.sf(abs(z_nri)))
    return {
        "idi": idi,
        "idi_p_asymp": p_idi_asymp,
        "nri_continuous": nri,
        "nri_events": nri_ev,
        "nri_nonevents": nri_ne,
        "nri_p_asymp": p_nri_asymp,
    }


def incremental_value_and_reclassification(
    y: np.ndarray,
    p_base: np.ndarray,
    p_new: np.ndarray,
    covariates: np.ndarray,
    *,
    n_perm: int = 2000,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Nested LR tests (delta G^2), covariate-adjusted AUROC, and calibrated IDI/NRI."""
    y = np.asarray(y, dtype=int)
    p_base = np.asarray(p_base, dtype=np.float64)
    p_new = np.asarray(p_new, dtype=np.float64)
    C = np.asarray(covariates, dtype=np.float64)
    if C.ndim == 1:
        C = C[:, None]
    C_std = (C - np.mean(C, axis=0)) / np.where(np.std(C, axis=0) > 0, np.std(C, axis=0), 1.0)
    l_base = logit(p_base)
    l_new = logit(p_new)
    l_base_z = (l_base - l_base.mean()) / (l_base.std() or 1.0)
    l_new_z = (l_new - l_new.mean()) / (l_new.std() or 1.0)

    X_cov = np.column_stack([np.ones(len(y)), C_std])
    X_cov_base = np.column_stack([X_cov, l_base_z])
    X_cov_new = np.column_stack([X_cov, l_new_z])
    X_cov_both = np.column_stack([X_cov, l_base_z, l_new_z])

    _, ll_cov = fit_logistic_irls(X_cov, y)
    b_cb, ll_cov_base = fit_logistic_irls(X_cov_base, y)
    b_cn, ll_cov_new = fit_logistic_irls(X_cov_new, y)
    _, ll_cov_both = fit_logistic_irls(X_cov_both, y)

    g2_new_over_cov = max(0.0, 2.0 * (ll_cov_new - ll_cov))
    g2_base_over_cov = max(0.0, 2.0 * (ll_cov_base - ll_cov))
    g2_new_over_cov_base = max(0.0, 2.0 * (ll_cov_both - ll_cov_base))
    g2_base_over_cov_new = max(0.0, 2.0 * (ll_cov_both - ll_cov_new))

    # Covariate-adjusted AUROC (Janes & Pepe control-regression residualization)
    ctrl = y == 0
    X_ctrl = X_cov[ctrl]
    coef_b = np.linalg.lstsq(X_ctrl, l_base[ctrl], rcond=None)[0]
    coef_n = np.linalg.lstsq(X_ctrl, l_new[ctrl], rcond=None)[0]
    adj_score_base = l_base - X_cov @ coef_b
    adj_score_new = l_new - X_cov @ coef_n
    adj_delong = delong_paired_test(y, adj_score_new, adj_score_base)

    # Calibrated probabilities for IDI/NRI: Cov+Base vs Cov+New, and Base(Platt) vs New(Platt)
    p_cov_base = expit(X_cov_base @ b_cb)
    p_cov_new = expit(X_cov_new @ b_cn)
    reclass_cov = _idi_and_nri(y, p_cov_base, p_cov_new)

    p_base_cal = calibrate_platt(y, p_base)
    p_new_cal = calibrate_platt(y, p_new)
    reclass_direct = _idi_and_nri(y, p_base_cal, p_new_cal)

    # Subject-level permutation & bootstrap for IDI / NRI / G^2
    rng = np.random.default_rng(seed)
    perm_idi = np.empty(n_perm, dtype=np.float64)
    perm_nri = np.empty(n_perm, dtype=np.float64)
    perm_g2 = np.empty(n_perm, dtype=np.float64)
    # Null for new vs base: exchangeability of p_new and p_base within subject
    for m in range(n_perm):
        sw = rng.random(len(y)) < 0.5
        p1 = np.where(sw, p_new_cal, p_base_cal)
        p2 = np.where(sw, p_base_cal, p_new_cal)
        rc = _idi_and_nri(y, p1, p2)
        perm_idi[m] = rc["idi"]
        perm_nri[m] = rc["nri_continuous"]
        # Null for G^2(cov+base+new vs cov+base): permute residual of l_new_z
        idx = rng.permutation(len(y))
        X_perm = np.column_stack([X_cov_base, l_new_z[idx]])
        _, ll_perm = fit_logistic_irls(X_perm, y)
        perm_g2[m] = max(0.0, 2.0 * (ll_perm - ll_cov_base))

    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    boot_idi = np.empty(n_boot, dtype=np.float64)
    boot_nri = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        ii = np.concatenate([
            rng.choice(pos, size=len(pos), replace=True),
            rng.choice(neg, size=len(neg), replace=True),
        ])
        rc = _idi_and_nri(y[ii], p_base_cal[ii], p_new_cal[ii])
        boot_idi[b] = rc["idi"]
        boot_nri[b] = rc["nri_continuous"]

    return {
        "g2_base_over_cov": float(g2_base_over_cov),
        "p_g2_base_over_cov": float(stats.chi2.sf(g2_base_over_cov, 1)),
        "g2_new_over_cov": float(g2_new_over_cov),
        "p_g2_new_over_cov": float(stats.chi2.sf(g2_new_over_cov, 1)),
        "g2_new_over_cov_base": float(g2_new_over_cov_base),
        "p_g2_new_over_cov_base_chi2": float(stats.chi2.sf(g2_new_over_cov_base, 1)),
        "p_g2_new_over_cov_base_perm": float((np.sum(perm_g2 >= g2_new_over_cov_base - 1e-12) + 1) / (n_perm + 1)),
        "g2_base_over_cov_new": float(g2_base_over_cov_new),
        "p_g2_base_over_cov_new_chi2": float(stats.chi2.sf(g2_base_over_cov_new, 1)),
        "adj_auroc_base": adj_delong["auroc_b"],
        "adj_auroc_new": adj_delong["auroc_a"],
        "adj_delta_auroc": adj_delong["delta_auroc"],
        "adj_delong_p": adj_delong["p_delong"],
        "direct_idi": reclass_direct["idi"],
        "direct_idi_ci95_low": float(np.quantile(boot_idi, 0.025)),
        "direct_idi_ci95_high": float(np.quantile(boot_idi, 0.975)),
        "direct_idi_p_asymp": reclass_direct["idi_p_asymp"],
        "direct_idi_p_perm": float((np.sum(np.abs(perm_idi) >= abs(reclass_direct["idi"]) - 1e-12) + 1) / (n_perm + 1)),
        "direct_nri": reclass_direct["nri_continuous"],
        "direct_nri_ci95_low": float(np.quantile(boot_nri, 0.025)),
        "direct_nri_ci95_high": float(np.quantile(boot_nri, 0.975)),
        "direct_nri_p_asymp": reclass_direct["nri_p_asymp"],
        "direct_nri_p_perm": float((np.sum(np.abs(perm_nri) >= abs(reclass_direct["nri_continuous"]) - 1e-12) + 1) / (n_perm + 1)),
        "cov_idi": reclass_cov["idi"],
        "cov_idi_p_asymp": reclass_cov["idi_p_asymp"],
        "cov_nri": reclass_cov["nri_continuous"],
        "cov_nri_p_asymp": reclass_cov["nri_p_asymp"],
    }


def cuzick_trend_test(values: np.ndarray, groups_ordered: np.ndarray) -> dict[str, float]:
    """Cuzick (1985) non-parametric trend test across ordered groups (e.g. 0, 1, 2)."""
    x = np.asarray(values, dtype=np.float64)
    g = np.asarray(groups_ordered, dtype=np.float64)
    n = len(x)
    ranks = stats.rankdata(x)
    # Tie correction
    _, counts = np.unique(x, return_counts=True)
    tie_corr = np.sum(counts * (counts**2 - 1)) / (n * (n**2 - 1)) if n > 1 else 0.0
    t_stat = float(np.sum(g * ranks))
    g_mean = float(np.mean(g))
    var_g = float(np.sum((g - g_mean) ** 2))
    e_t = 0.5 * (n + 1) * np.sum(g)
    var_t = (n + 1) / 12.0 * (1.0 - tie_corr) * var_g
    z = (t_stat - e_t) / np.sqrt(var_t) if var_t > 0 else 0.0
    return {"z": float(z), "p_two_sided": float(2.0 * stats.norm.sf(abs(z)))}


def holm_adjust(p_values: np.ndarray | list[float]) -> np.ndarray:
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    adj = np.empty(m, dtype=np.float64)
    adj[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(m, 0, -1)))
    return adj


def bh_fdr(p_values: np.ndarray | list[float]) -> np.ndarray:
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    adj = np.empty(m, dtype=np.float64)
    adj[order] = np.minimum(1.0, np.minimum.accumulate(ranked[::-1])[::-1])
    return adj
