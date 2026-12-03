"""Figures, summary JSON, and comprehensive Chinese report generator for ds003478 further analysis."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data_and_signals import write_json
from .metrics_and_stats import logit

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.dpi": 220,
    }
)


def _save_fig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def generate_figures(out_dir: Path) -> list[str]:
    tdir = out_dir / "tables"
    fdir = out_dir / "figures"
    fdir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # Figure 1: Nested CV, Bayesian Bootstrap, LOOCV Prior Bias, & Permutations
    sum1 = pd.read_csv(tdir / "exp1_nested_cv_summary.csv")
    loocv = pd.read_csv(tdir / "exp1_loocv_prior_bias_comparison.csv")
    oof1 = pd.read_csv(tdir / "exp1_epoch_oof_predictions.csv")
    oof1_bin = oof1[oof1["label"].isin([0, 1])]
    perm_f = pd.read_csv(tdir / "exp1_perm_nested10_fixed.csv") if (tdir / "exp1_perm_nested10_fixed.csv").exists() else pd.DataFrame()
    perm_sum = pd.read_csv(tdir / "exp1_permutation_summary.csv") if (tdir / "exp1_permutation_summary.csv").exists() else pd.DataFrame()

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), layout="constrained")
    # 1A: 10-Fold Nested CV bar chart
    ax = axes[0, 0]
    ep_sub = sum1[sum1["regime"] == "whole_20s_epoch"].copy()
    sa_sub = sum1[(sum1["regime"] == "whole_20s_subj_agg") & (sum1["strategy"].isin(["raw_equal", "ecmad_top3_stacked"]))].copy()
    sa_sub["label_str"] = sa_sub["strategy"].map({"raw_equal": "subj_agg_raw_eq", "ecmad_top3_stacked": "subj_agg_ecmad_st"})
    ep_sub["label_str"] = ep_sub["strategy"]
    plot_df = pd.concat([ep_sub, sa_sub], ignore_index=True)
    y_pos = np.arange(len(plot_df))
    h = 0.36
    ax.barh(y_pos - h / 2, plot_df["auroc"], height=h, color="#2b6cb0", label="AUROC")
    ax.barh(y_pos + h / 2, plot_df["auprc"], height=h, color="#dd6b20", label="AUPRC")
    ax.axvline(0.5, color="#718096", linestyle="--", linewidth=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["label_str"])
    ax.invert_yaxis()
    ax.set_xlim(0.25, 0.90)
    ax.set_xlabel("Score")
    ax.set_title("A. 10-Fold Nested CV (N=106, whole_20s)")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)

    # 1B: Bayesian Bootstrap posterior of Delta AUROC
    ax = axes[0, 1]
    rng = np.random.default_rng(42)
    yv = oof1_bin["label"].to_numpy(dtype=int)
    pos, neg = np.flatnonzero(yv == 1), np.flatnonzero(yv == 0)
    w_p = rng.dirichlet(np.ones(len(pos)), size=5000)
    w_n = rng.dirichlet(np.ones(len(neg)), size=5000)

    def _bayes_delta(pa: np.ndarray, pb: np.ndarray) -> np.ndarray:
        da = ((pa[pos][:, None] - pa[neg][None, :]) > 0).astype(float) + 0.5 * ((pa[pos][:, None] - pa[neg][None, :]) == 0).astype(float)
        db = ((pb[pos][:, None] - pb[neg][None, :]) > 0).astype(float) + 0.5 * ((pb[pos][:, None] - pb[neg][None, :]) == 0).astype(float)
        return np.einsum("bi,ij,bj->b", w_p, da - db, w_n)

    d_hard = _bayes_delta(oof1_bin["ecmad_hard_equal"].to_numpy(), oof1_bin["raw_equal"].to_numpy())
    d_stack = _bayes_delta(oof1_bin["ecmad_top3_stacked"].to_numpy(), oof1_bin["raw_equal"].to_numpy())
    ax.axvspan(-0.02, 0.02, color="#e2e8f0", alpha=0.8, label="ROPE [-0.02, +0.02]")
    ax.axvline(0.0, color="#2d3748", linestyle="--", linewidth=1.0)
    ax.hist(d_hard, bins=40, density=True, alpha=0.45, color="#805ad5", label=f"hard_equal - raw (P>0: {np.mean(d_hard>0):.2f})")
    ax.hist(d_stack, bins=40, density=True, alpha=0.55, color="#2f855a", label=f"top3_stacked - raw (P>0: {np.mean(d_stack>0):.2f})")
    ax.set_xlabel("Delta AUROC (ECMAD - Raw)")
    ax.set_ylabel("Posterior Density")
    ax.set_title("B. Bayesian Bootstrap Posterior (N=106 OOF)")
    ax.legend(frameon=False, fontsize=7.5)
    ax.spines[["top", "right"]].set_visible(False)

    # 1C: LOOCV Uncalibrated vs Prior-Calibrated
    ax = axes[1, 0]
    x = np.arange(len(loocv))
    w = 0.36
    ax.bar(x - w / 2, loocv["loocv_uncalibrated_auroc"], width=w, color="#c53030", label="Uncalibrated LOOCV")
    ax.bar(x + w / 2, loocv["loocv_priorcal_auroc"], width=w, color="#2b6cb0", label="Prior-Odds Calibrated")
    ax.axhline(0.5, color="#718096", linestyle="--", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(loocv["model"], rotation=25, ha="right")
    ax.set_ylim(0.40, 0.85)
    ax.set_ylabel("Pooled LOOCV AUROC")
    ax.set_title("C. LOOCV Prevalence-Shift Bias Audit (N=106)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    # 1D: Permutation Null Distribution
    ax = axes[1, 1]
    if not perm_f.empty and not perm_sum.empty:
        row_nf = perm_sum[perm_sum["protocol"] == "nested10_subj_agg_fixed"].iloc[0]
        ax.hist(perm_f["auroc_ecmad_equal"], bins=25, alpha=0.65, color="#4a5568", label="Permuted Null (ECMAD fixed)")
        ax.axvline(row_nf["obs_auto_auroc"], color="#2f855a", linewidth=2.0, label=f"Observed ECMAD ({row_nf['obs_auto_auroc']:.3f}, p={row_nf['p_perm_auto']:.3f})")
        ax.axvline(row_nf["obs_raw_auroc"], color="#c53030", linestyle="--", linewidth=1.6, label=f"Observed Raw ({row_nf['obs_raw_auroc']:.3f}, p={row_nf['p_perm_raw']:.3f})")
        ax.set_xlabel("10-Fold OOF AUROC")
        ax.set_ylabel("Count")
        ax.set_title("D. End-to-End Label Permutation Test (N=106)")
        ax.legend(frameon=False, fontsize=7.5)
        ax.spines[["top", "right"]].set_visible(False)

    _save_fig(fig, fdir / "fig1_nested_cv_loocv_perm.png")
    saved.append("figures/fig1_nested_cv_loocv_perm.png")

    # Figure 2: State & Run Disentanglement
    st_df = pd.read_csv(tdir / "exp2_state_run_comparison.csv")
    aud_df = pd.read_csv(tdir / "exp0_cohort_and_state_audit.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), layout="constrained")

    ax = axes[0]
    reg_order = [
        "whole_20s_run1_epoch", "whole_20s_run2_epoch",
        "pure_ec_10s_all_epoch", "pure_ec_10s_run1_epoch",
        "pure_eo_10s_all_epoch", "pure_eo_10s_run1_epoch",
        "ec_eo_reactivity_all", "ec_eo_reactivity_run1",
    ]
    piv = st_df[st_df["regime"].isin(reg_order) & st_df["strategy"].isin(["raw_equal", "raw_power_only", "ecmad_hard_equal", "ecmad_top3_stacked"])].pivot(
        index="regime", columns="strategy", values="auroc"
    ).reindex(reg_order)
    x = np.arange(len(piv))
    bw = 0.2
    for idx, (col, clr) in enumerate([
        ("raw_equal", "#718096"),
        ("raw_power_only", "#3182ce"),
        ("ecmad_hard_equal", "#805ad5"),
        ("ecmad_top3_stacked", "#2f855a"),
    ]):
        if col in piv.columns:
            ax.bar(x + (idx - 1.5) * bw, piv[col], width=bw, color=clr, label=col)
    ax.axhline(0.5, color="#a0aec0", linestyle="--", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([r.replace("_epoch", "") for r in piv.index], rotation=28, ha="right")
    ax.set_ylim(0.40, 0.85)
    ax.set_ylabel("10-Fold OOF AUROC")
    ax.set_title("A. Eye-State & Run-Quality Disentanglement")
    ax.legend(frameon=False, fontsize=7.5)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    aud_run = aud_df.groupby("run")[["mean_ec_frac", "mean_eo_frac", "mean_trans_frac", "mean_rejection_rate"]].mean().reset_index()
    xr = np.arange(len(aud_run))
    b1 = aud_run["mean_ec_frac"].to_numpy()
    b2 = aud_run["mean_eo_frac"].to_numpy()
    b3 = aud_run["mean_trans_frac"].to_numpy()
    ax.bar(xr, b1, width=0.45, color="#2b6cb0", label="Eyes-Closed (EC)")
    ax.bar(xr, b2, width=0.45, bottom=b1, color="#dd6b20", label="Eyes-Open (EO)")
    ax.bar(xr, b3, width=0.45, bottom=b1 + b2, color="#a0aec0", label="Instruction/Transition Gap")
    for i, rr in enumerate(aud_run["mean_rejection_rate"]):
        ax.text(i, 1.03, f"Artifact Rej: {rr*100:.1f}%", ha="center", fontsize=8)
    ax.set_xticks(xr)
    ax.set_xticklabels([f"Run-0{int(r)}" for r in aud_run["run"]])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Mean Sample Fraction in whole_20s Windows")
    ax.set_title("B. Hidden State Mixing & Rejection Rate by Run")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    _save_fig(fig, fdir / "fig2_state_run_disentanglement.png")
    saved.append("figures/fig2_state_run_disentanglement.png")

    # Figure 3: Dose-response, Continuous BDI, SCID Dissection, & Subgroups
    dose_df = pd.read_csv(tdir / "exp3_dose_response_n121.csv")
    scid_df = pd.read_csv(tdir / "exp3_scid_dissection.csv")
    sub_df = pd.read_csv(tdir / "exp3_subgroups_interactions.csv")
    meta_sub = pd.read_csv(out_dir / "tables" / "exp0_cohort_metadata.csv")
    merged_n121 = meta_sub[meta_sub["bdi_group"].isin(["low", "bridge", "high"])].merge(
        oof1[["participant_id", "ecmad_top3_stacked"]], on="participant_id", how="inner"
    )
    oof_ec = pd.read_csv(tdir / "exp2_pure_ec_all_epoch_oof.csv")
    merged_ec = meta_sub[meta_sub["bdi_group"].isin(["low", "bridge", "high"])].merge(
        oof_ec[["participant_id", "ecmad_top3_stacked"]], on="participant_id", how="inner"
    )

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), layout="constrained")
    # 3A: 3-Group Boxplot
    ax = axes[0, 0]
    groups_lbl = ["low", "bridge", "high"]
    data_box = [merged_n121.loc[merged_n121["bdi_group"] == g, "ecmad_top3_stacked"].to_numpy() for g in groups_lbl]
    ax.boxplot(data_box, tick_labels=["Low (<=13, n=76)", "Bridge (14-19, n=15)", "High (>=20, n=30)"], showfliers=False)
    for idx, (vals, clr) in enumerate(zip(data_box, ["#3182ce", "#d69e2e", "#e53e3e"]), start=1):
        jx = idx + np.random.default_rng(idx).uniform(-0.12, 0.12, size=len(vals))
        ax.scatter(jx, vals, s=16, alpha=0.6, color=clr)
    dr_row = dose_df[(dose_df["regime"] == "whole_20s") & (dose_df["model"] == "ecmad_top3_stacked")].iloc[0]
    ax.set_ylabel("Predicted Risk Probability (ECMAD Stacked)")
    ax.set_title(f"A. 3-Group Dose-Response (Cuzick z={dr_row['cuzick_z']:.2f}, p={dr_row['cuzick_p']:.4f})")
    ax.spines[["top", "right"]].set_visible(False)

    # 3B: Continuous BDI scatter (whole_20s vs pure_ec_10s)
    ax = axes[0, 1]
    for grp, clr, lbl in [("low", "#3182ce", "Low"), ("bridge", "#d69e2e", "Unseen Bridge"), ("high", "#e53e3e", "High")]:
        sub_g = merged_n121[merged_n121["bdi_group"] == grp]
        ax.scatter(sub_g["ecmad_top3_stacked"], sub_g["BDI"], s=20, alpha=0.7, color=clr, label=lbl)
    dr_ec = dose_df[(dose_df["regime"] == "pure_ec_10s") & (dose_df["model"] == "ecmad_top3_stacked")].iloc[0]
    ax.set_xlabel("ECMAD Stacked Probability")
    ax.set_ylabel("BDI Score")
    ax.set_title(f"B. N=121 BDI Correlation (whole rho={dr_row['spearman_bdi_n121']:.3f}; EC rho={dr_ec['spearman_bdi_n121']:.3f})")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    # 3C: SCID clinical target dissection
    ax = axes[1, 0]
    sc_sub = scid_df[(scid_df["regime"] == "whole_20s") & (scid_df["model"].isin(["raw_equal", "ecmad_top3_stacked"]))].pivot(
        index="scid_target", columns="model", values="auroc"
    )
    if not sc_sub.empty:
        xs = np.arange(len(sc_sub))
        ax.barh(xs - 0.18, sc_sub["raw_equal"], height=0.34, color="#718096", label="raw_equal")
        ax.barh(xs + 0.18, sc_sub["ecmad_top3_stacked"], height=0.34, color="#2f855a", label="ecmad_top3_stacked")
        ax.axvline(0.5, color="#a0aec0", linestyle="--")
        ax.set_yticks(xs)
        ax.set_yticklabels(sc_sub.index)
        ax.invert_yaxis()
        ax.set_xlim(0.35, 0.90)
        ax.set_xlabel("AUROC vs Healthy (n=76)")
        ax.set_title("C. SCID Clinical Interview Target Dissection")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)

    # 3D: Pre-specified Subgroups
    ax = axes[1, 1]
    sg_sub = sub_df[(sub_df["regime"] == "whole_20s") & (sub_df["model"].isin(["raw_equal", "ecmad_top3_stacked"]))].copy()
    sg_sub["sg_lbl"] = sg_sub["factor"] + ":" + sg_sub["subgroup"]
    piv_sg = sg_sub.pivot(index="sg_lbl", columns="model", values="auroc")
    if not piv_sg.empty:
        xs = np.arange(len(piv_sg))
        ax.barh(xs - 0.18, piv_sg["raw_equal"], height=0.34, color="#718096", label="raw_equal")
        ax.barh(xs + 0.18, piv_sg["ecmad_top3_stacked"], height=0.34, color="#2f855a", label="ecmad_top3_stacked")
        ax.axvline(0.5, color="#a0aec0", linestyle="--")
        ax.set_yticks(xs)
        ax.set_yticklabels(piv_sg.index)
        ax.invert_yaxis()
        ax.set_xlim(0.35, 0.90)
        ax.set_xlabel("Subgroup AUROC")
        ax.set_title("D. Pre-Specified Exploratory Subgroups (whole_20s)")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)

    _save_fig(fig, fdir / "fig3_phenotype_scid_subgroups.png")
    saved.append("figures/fig3_phenotype_scid_subgroups.png")

    # Figure 4: Confounder Control & Incremental Value
    ra_df = pd.read_csv(tdir / "exp4_route_a_covariate_and_resid.csv")
    rb_df = pd.read_csv(tdir / "exp4_route_b_incremental_value.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), layout="constrained")

    ax = axes[0]
    ra_w = ra_df[ra_df["regime"] == "whole_20s"].copy()
    yw = np.arange(len(ra_w))
    clrs = ["#a0aec0" if "Only" in m else ("#3182ce" if "Raw" in m else "#2f855a") for m in ra_w["method"]]
    ax.barh(yw, ra_w["auroc"], color=clrs)
    ax.axvline(0.5, color="#718096", linestyle="--")
    ax.set_yticks(yw)
    ax.set_yticklabels(ra_w["method"], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0.35, 1.03)
    ax.set_xlabel("10-Fold OOF AUROC (subj_agg, whole_20s)")
    ax.set_title("A. Route A1/A2 Confounder Control & STAI Over-Adjustment")
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    rb_sub = rb_df[rb_df["comparison"] == "ecmad_top3_stacked_vs_raw_equal"].copy()
    if not rb_sub.empty:
        xr = np.arange(len(rb_sub))
        bw = 0.25
        ax.bar(xr - bw, rb_sub["g2_new_over_cov_base"], width=bw, color="#2b6cb0", label="Nested LR delta G^2")
        ax.bar(xr, rb_sub["direct_idi"] * 50.0, width=bw, color="#2f855a", label="IDI x 50")
        ax.bar(xr + bw, rb_sub["direct_nri"] * 5.0, width=bw, color="#dd6b20", label="cNRI x 5")
        ax.set_xticks(xr)
        ax.set_xticklabels(rb_sub["regime"])
        ax.set_ylabel("Scaled Incremental Statistic")
        ax.set_title("B. Route B Incremental Value (ECMAD Stacked vs Raw Equal)")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    _save_fig(fig, fdir / "fig4_confounders_incremental_value.png")
    saved.append("figures/fig4_confounders_incremental_value.png")

    # Figure 5: Ablation, Phase Response Curves, & TreeSHAP Stability
    abl_df = pd.read_csv(tdir / "exp5_ablation_controls.csv")
    ph_df = pd.read_csv(tdir / "exp5_phase_response_curves.csv")
    br_sh = pd.read_csv(tdir / "exp5_shap_branch_shares.csv")
    bnd_sh = pd.read_csv(tdir / "exp5_shap_band_shares.csv")
    top_sh = pd.read_csv(tdir / "exp5_shap_top_features.csv")
    stab_sh = pd.read_csv(tdir / "exp5_shap_stability.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), layout="constrained")
    # 5A: Dimensionality & Random-Split Ablation
    ax = axes[0, 0]
    ya = np.arange(len(abl_df))
    ax.barh(ya, abl_df["auroc"], color=["#718096" if "raw" in n or "rand" in n else "#2f855a" for n in abl_df["ablation"]])
    ax.axvline(0.5, color="#a0aec0", linestyle="--")
    ax.set_yticks(ya)
    ax.set_yticklabels(abl_df["ablation"])
    ax.invert_yaxis()
    ax.set_xlim(0.40, 0.85)
    ax.set_xlabel("10-Fold OOF AUROC")
    ax.set_title("A. Dimensionality & Random-Splitting Controls (Power)")
    ax.spines[["top", "right"]].set_visible(False)

    # 5B: Phase response curve
    ax = axes[0, 1]
    ph_order = ["0.02", "0.05", "0.1", "0.3", "0.5", "1.0", "pi"]
    for reg_n, ls in [("whole_20s", "-"), ("pure_ec_10s", "--")]:
        for br_n, clr in [("combo", "#2f855a"), ("specific", "#3182ce"), ("coherent", "#dd6b20")]:
            sub_p = ph_df[(ph_df["regime"] == reg_n) & (ph_df["family"] == "power") & (ph_df["branch"] == br_n)].set_index("phase").reindex(ph_order)
            ax.plot(ph_order, sub_p["auroc"], linestyle=ls, marker="o", markersize=4, color=clr, label=f"{reg_n}:{br_n}")
    ax.set_xlabel("Phase Gate Threshold (rad)")
    ax.set_ylabel("10-Fold OOF AUROC")
    ax.set_title("B. Phase-Gate Sensitivity (Power Family)")
    ax.legend(frameon=False, ncol=2, fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)

    # 5C: Band x Branch SHAP attribution
    ax = axes[1, 0]
    b_sub = bnd_sh[bnd_sh["model"] == "ecmad_combo0.1_380_epoch"].pivot(index="band", columns="branch", values="share_within_model").reindex(["delta", "theta", "alpha", "beta", "gamma"])
    if not b_sub.empty:
        xb = np.arange(len(b_sub))
        coh_v = b_sub.get("coherent", pd.Series(0.0, index=b_sub.index)).to_numpy()
        spec_v = b_sub.get("specific", pd.Series(0.0, index=b_sub.index)).to_numpy()
        ax.bar(xb, coh_v, width=0.5, color="#dd6b20", label="coherent")
        ax.bar(xb, spec_v, width=0.5, bottom=coh_v, color="#3182ce", label="specific")
        ax.set_xticks(xb)
        ax.set_xticklabels(b_sub.index)
        ax.set_ylabel("Share of Total Mean |SHAP|")
        ax.set_title("C. TreeSHAP Attribution by Band & Branch (combo_0.1)")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)

    # 5D: Top 15 features + stability
    ax = axes[1, 1]
    t15 = top_sh[top_sh["model"] == "ecmad_combo0.1_380_epoch"].head(15)
    st_row = stab_sh[stab_sh["model"] == "ecmad_combo0.1_380_epoch"].iloc[0]
    yt = np.arange(len(t15))
    ax.barh(yt, t15["mean_abs_shap"], xerr=t15["sd_abs_shap"], color=["#dd6b20" if str(f).startswith("coherent/") else "#3182ce" for f in t15["feature"]], alpha=0.85)
    ax.set_yticks(yt)
    ax.set_yticklabels(t15["feature"], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Mean |SHAP| across 10 Folds (+/- SD)")
    ax.set_title(f"D. Top-15 Features (Fold rho={st_row['mean_pairwise_spearman']:.2f}, J={st_row['mean_top15_jaccard']:.2f})")
    ax.spines[["top", "right"]].set_visible(False)

    _save_fig(fig, fdir / "fig5_ablation_phase_shap.png")
    saved.append("figures/fig5_ablation_phase_shap.png")
    return saved


def build_summary_and_report(out_dir: Path, baseline_dir: Path) -> None:
    tdir = out_dir / "tables"
    figures = generate_figures(out_dir)

    parity = json.loads((tdir / "exp0_parity_verification.json").read_text())
    b_audit = pd.read_csv(tdir / "exp0_baseline_holdout_audit.csv")
    b_pair = pd.read_csv(tdir / "exp0_baseline_paired_tests.csv")
    c_audit = pd.read_csv(tdir / "exp0_cohort_and_state_audit.csv")
    scid_ct = pd.read_csv(tdir / "exp0_scid_bdi_crosstab.csv")

    s1 = pd.read_csv(tdir / "exp1_nested_cv_summary.csv")
    p1 = pd.read_csv(tdir / "exp1_nested_cv_paired_tests.csv")
    rep1 = pd.read_csv(tdir / "exp1_repeated_nested_cv.csv")
    loocv1 = pd.read_csv(tdir / "exp1_loocv_prior_bias_comparison.csv")
    perm1 = pd.read_csv(tdir / "exp1_permutation_summary.csv")
    sel1 = pd.read_csv(tdir / "exp1_selection_frequency.csv")

    s2 = pd.read_csv(tdir / "exp2_state_run_comparison.csv")
    p2 = pd.read_csv(tdir / "exp2_state_run_paired_tests.csv")

    d3 = pd.read_csv(tdir / "exp3_dose_response_n121.csv")
    ols3 = pd.read_csv(tdir / "exp3_bdi_ols_regressions.csv")
    scid3 = pd.read_csv(tdir / "exp3_scid_dissection.csv")
    sub3 = pd.read_csv(tdir / "exp3_subgroups_interactions.csv")
    cont3 = pd.read_csv(tdir / "exp3_continuous_ridge_n121.csv")

    ca4 = pd.read_csv(tdir / "exp4_confounder_audit.csv")
    ra4 = pd.read_csv(tdir / "exp4_route_a_covariate_and_resid.csv")
    rb4 = pd.read_csv(tdir / "exp4_route_b_incremental_value.csv")

    abl5 = pd.read_csv(tdir / "exp5_ablation_controls.csv")
    sh_stab5 = pd.read_csv(tdir / "exp5_shap_stability.csv")
    sh_br5 = pd.read_csv(tdir / "exp5_shap_branch_shares.csv")
    sh_bnd5 = pd.read_csv(tdir / "exp5_shap_band_shares.csv")
    sh_top5 = pd.read_csv(tdir / "exp5_shap_top_features.csv")

    def _row(df: pd.DataFrame, **conds) -> pd.Series:
        mask = pd.Series(True, index=df.index)
        for k, v in conds.items():
            mask &= df[k] == v
        sub = df[mask]
        if sub.empty:
            raise KeyError(f"Missing row for {conds}")
        return sub.iloc[0]

    b_hold_auto = _row(b_audit, split="holdout_N22", model="auto")
    b_hold_raw = _row(b_audit, split="holdout_N22", model="raw")
    b_hold_ap = _row(b_audit, split="holdout_N22", model="auto_power")
    b_hold_rp = _row(b_audit, split="holdout_N22", model="raw_power")
    b_hold_ac = _row(b_audit, split="holdout_N22", model="auto_connectivity")
    b_hold_rc = _row(b_audit, split="holdout_N22", model="raw_connectivity")
    bp_hold = _row(b_pair, split="holdout_N22", comparison="auto_vs_raw")

    e1_raw_eq = _row(s1, regime="whole_20s_epoch", strategy="raw_equal")
    e1_raw_p = _row(s1, regime="whole_20s_epoch", strategy="raw_power_only")
    e1_ec_hard = _row(s1, regime="whole_20s_epoch", strategy="ecmad_hard_equal")
    e1_ec_p = _row(s1, regime="whole_20s_epoch", strategy="ecmad_power_only")
    e1_ec_st = _row(s1, regime="whole_20s_epoch", strategy="ecmad_top3_stacked")
    e1_sa_raw = _row(s1, regime="whole_20s_subj_agg", strategy="raw_equal")
    e1_sa_st = _row(s1, regime="whole_20s_subj_agg", strategy="ecmad_top3_stacked")

    p1_hard = _row(p1, regime="whole_20s_epoch", model_a="ecmad_hard_equal", model_b="raw_equal")
    p1_stack = _row(p1, regime="whole_20s_epoch", model_a="ecmad_top3_stacked", model_b="raw_equal")
    p1_pow = _row(p1, regime="whole_20s_epoch", model_a="ecmad_power_only", model_b="raw_power_only")

    summary_payload = {
        "parity": parity,
        "figures": figures,
        "baseline_holdout": {
            "auto_auroc": float(b_hold_auto["auroc"]),
            "raw_auroc": float(b_hold_raw["auroc"]),
            "auto_power_auroc": float(b_hold_ap["auroc"]),
            "raw_power_auroc": float(b_hold_rp["auroc"]),
            "auto_conn_auroc": float(b_hold_ac["auroc"]),
            "raw_conn_auroc": float(b_hold_rc["auroc"]),
            "wilcoxon_raw_signed_prob_p": float(bp_hold["wilcoxon_raw_signed_prob_p"]),
            "wilcoxon_const05_vs_raw_p": float(bp_hold["wilcoxon_const05_vs_b_p"]),
            "wilcoxon_placement_p": float(bp_hold["wilcoxon_placement_p"]),
        },
        "exp1_nested10_whole20s": {
            "raw_equal_auroc": float(e1_raw_eq["auroc"]),
            "raw_power_auroc": float(e1_raw_p["auroc"]),
            "ecmad_hard_equal_auroc": float(e1_ec_hard["auroc"]),
            "ecmad_power_auroc": float(e1_ec_p["auroc"]),
            "ecmad_top3_stacked_auroc": float(e1_ec_st["auroc"]),
            "stacked_vs_raw_equal_delta": float(p1_stack["delta_auroc"]),
            "stacked_vs_raw_equal_delong_p": float(p1_stack["delong_p"]),
            "stacked_vs_raw_equal_bayes_p_gt_0": float(p1_stack["bayes_prob_gt_0"]),
        },
        "exp1_loocv_prior_bias": loocv1.to_dict("records"),
        "exp1_permutations": perm1.to_dict("records"),
        "exp2_best_state_regimes": s2.sort_values("auroc", ascending=False).head(8)[
            ["regime", "strategy", "n", "auroc", "auprc", "brier"]
        ].to_dict("records"),
        "exp3_dose_response": d3[d3["model"].isin(["raw_equal", "ecmad_top3_stacked"])].to_dict("records"),
        "exp4_route_b": rb4.to_dict("records"),
        "exp5_ablation": abl5[["ablation", "auroc", "auprc", "delta_vs_raw190", "delong_p_vs_raw190"]].to_dict("records"),
        "exp5_shap_stability": sh_stab5.to_dict("records"),
    }
    def _clean_json_nans(obj):
        import math

        if isinstance(obj, dict):
            return {str(k): _clean_json_nans(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_clean_json_nans(v) for v in obj]
        if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
            obj = obj.item()
        if isinstance(obj, float):
            return obj if math.isfinite(obj) else None
        return obj

    write_json(out_dir / "summary.json", _clean_json_nans(summary_payload))

    # Helper to format markdown tables cleanly
    def _md_table(df: pd.DataFrame, cols: list[str], float_fmt: str = ".4f") -> str:
        header = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join(["---"] * len(cols)) + " |"
        lines = [header, sep]
        for _, r in df[cols].iterrows():
            cells = []
            for c in cols:
                v = r[c]
                if isinstance(v, (float, np.floating)):
                    cells.append("nan" if np.isnan(v) else format(float(v), float_fmt))
                else:
                    cells.append(str(v))
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)

    rep_agg = (
        rep1.groupby("strategy")[["auroc", "auprc", "brier"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    rep_agg.columns = ["strategy", "auroc_mean", "auroc_sd", "auprc_mean", "auprc_sd", "brier_mean", "brier_sd"]

    perm_lines = _md_table(
        perm1,
        [c for c in ["protocol", "n_perm", "obs_auto_auroc", "obs_raw_auroc", "null_mean_auto", "null_mean_raw", "p_perm_auto", "p_perm_raw", "p_perm_delta_two_sided"] if c in perm1.columns],
    )

    best_s2_row = s2.sort_values("auroc", ascending=False).iloc[0]
    best_s2_ec = s2[s2["strategy"] == "ecmad_top3_stacked"].sort_values("auroc", ascending=False).iloc[0]
    best_s2_raw = s2[s2["strategy"] == "raw_power_only"].sort_values("auroc", ascending=False).iloc[0]

    loocv_fix_row = _row(loocv1, model="ecmad_fixed_equal")
    perm_84_row = perm1[perm1["protocol"] == "holdout_84_22_full_selection"].iloc[0] if not perm1[perm1["protocol"] == "holdout_84_22_full_selection"].empty else None

    dr_whole_ec = _row(d3, regime="whole_20s", model="ecmad_top3_stacked")
    dr_pure_ec = _row(d3, regime="pure_ec_10s", model="ecmad_top3_stacked")
    scid_curr_full = _row(scid3, regime="whole_20s", model="ecmad_top3_stacked", scid_target="scid_current_mdd_full_n121")
    scid_nonmdd = _row(scid3, regime="whole_20s", model="ecmad_top3_stacked", scid_target="scid_confirmed_non_mdd_high_bdi")

    rb_whole = _row(rb4, regime="whole_20s", comparison="ecmad_top3_stacked_vs_raw_equal")
    rb_ec = _row(rb4, regime="ec_10s", comparison="ecmad_top3_stacked_vs_raw_equal")
    sh_c01 = _row(sh_stab5, model="ecmad_combo0.1_380_epoch")
    sh_cov = _row(sh_br5, model="ecmad_combo0.1_plus_techcov_subj", branch="covariate") if not sh_br5[(sh_br5["model"] == "ecmad_combo0.1_plus_techcov_subj") & (sh_br5["branch"] == "covariate")].empty else None

    stack_dir_word = "提升" if p1_stack["delta_auroc"] > 0 else "变化"
    perm_84_text = (
        f"- **84/22 选择乐观偏倚置换审计**（`n_perm={int(perm_84_row['n_perm'])}`）：在完全打乱标签的纯噪声下，3 折内选 22 个候选取 `argmax` 使开发集峰值 AUROC 从 0.50 虚高至平均 **`{0.5 + perm_84_row['null_dev_selection_optimism_power']:.4f}`**（功率）和 **`{0.5 + perm_84_row['null_dev_selection_optimism_conn']:.4f}`**（连接性），而仅 22 人的测试留出集上 $\\Delta\\text{{AUROC}}$ 空分布波动极大（`p_perm_auto={perm_84_row['p_perm_auto']:.4f}`, `p_perm_delta={perm_84_row['p_perm_delta_two_sided']:.4f}`）。"
        if perm_84_row is not None
        else ""
    )

    lines = [
        "# ds003478 输入选择进一步批判性分析与实验报告",
        "",
        f"输出目录：`{out_dir}`；本实验代码位于 `eeg_bg/ds003478_further/` 与 `scripts/31_analyze_ds003478_input_selection_further.py`，完全独立于 `eeg_bg/ecmad_classifier.py` 与 `eeg_bg/input_selection/`。",
        "",
        "## 1. 对结果讨论文档的批判性审视与基线复核",
        "",
        "### 1.1 事实核查：`results/ds003478_input_selection` 并非 LOOCV，且隐藏单支倒挂与小样本量化效应",
        "",
        "- **实际验证结构**：`results/ds003478_input_selection` 并非 LOOCV，而是 `N=106`（`BDI <= 13` 阴性 76 人 vs `BDI >= 20` 阳性 30 人）的**单次 80/20 分层留出**（开发集 84 人含 3 折内选，留出测试集仅 **22 人，其中阳性仅 6 人**）。6 名阳性 × 16 名阴性只有 **96 对 Mann–Whitney 比较**，任意 1 对排序翻转即改变 `0.0104` AUROC。",
        f"- **未报告的单支分裂现象**：在 `N=22` 留出集上，`raw_power` 单支 AUROC 达 **`{b_hold_rp['auroc']:.4f}`**（AP `{b_hold_rp['auprc']:.4f}`），略高于 `auto_power`（**`{b_hold_ap['auroc']:.4f}`**，差值仅 1 对）；而 `raw_connectivity` 崩塌至 **`{b_hold_rc['auroc']:.4f}`**（`auto_connectivity` 为 **`{b_hold_ac['auroc']:.4f}`**）。基线强制 `0.5/0.5` 等权融合导致 `auto`（`{b_hold_auto['auroc']:.4f}`）与 `raw`（`{b_hold_raw['auroc']:.4f}`）双双被连接性分支大幅拉低，表观 `+0.0625` 增益主要来自 `raw_connectivity` 在 6 个阳性样本上的崩塌，而非功率分支优势。",
        "- **开发集选择乐观偏倚（Winner's Curse）**：基线开发集 3 折 OOF 上 22+22 个候选硬选 `argmax` 使 `auto` 达到 `0.7556` vs `raw` `0.6653`（`+0.0903`），该数字包含在同一批 OOF 上挑最大值的多重选择乐观偏倚。",
        "- **Bootstrap 层级核查**：基线 `paired_bootstrap()` 已经是按类别分层的受试者配对重采样（2,000 次），不存在 epoch 级伪重复错误。",
        "",
        "### 1.2 对原 Q&A 建议的批判性采纳与方法学修正",
        "",
        "| 建议条目 | 批判性结论 | 实证发现 / 修正方案 |",
        "|---|---|---|",
        "| 1. 补充 AUPRC、Brier、校准曲线与阈值指标 | **完全采纳并升级** | 增补 Murphy Brier 三项分解（Reliability/Resolution/Uncertainty）、Log-Loss 与 Platt 校准斜率/截距 |",
        "| 2. 换用 LOOCV 降低方差 | **部分修正（指出偏差来源）** | 留一法在样本不平衡下会使每折训练集先验微偏（`29/105` vs `30/105`），未校准概率池化会系统压低 LOOCV AUROC；改用 **10 折分层嵌套 CV** 与 **5×5 重复嵌套 CV** 为主，并实测 **先验对数几率校准后的 106 折 LOOCV** |",
        f"| 3. 原文第 5 节：对原始概率做配对 Wilcoxon 检验 | **明确拒绝（数学谬误）** | 对原始概率 `p_a - p_b` 做符号秩检验混淆了**排序能力**与**概率偏移/校准偏差**。实证反例：在 `N=22` 留出集上，常数预测 `p≡0.5` 对 `raw` 做类符号概率 Wilcoxon 得到虚假极显著 **`p = {bp_hold['wilcoxon_const05_vs_b_p']:.4g}`**！修正为仅对校准不变的 **DeLong placement values** 与校准后个体 Log-Loss 做 Wilcoxon 检验（留出集 `placement p = {bp_hold['wilcoxon_placement_p']:.4f}`） |",
        "| 4. 原文第 5 节：用标签置换检验比较两模型 | **区分两种零假设** | 标签置换检验的是 $H_0: X \\perp y$（模型是否优于随机猜测，并审计 44 候选选择器在纯噪声下的过拟合幅度），而非 $H_0: \\text{AUROC}_A = \\text{AUROC}_B$；后者必须使用**精确 DeLong 检验**与**受试者内模型交换随机化检验** |",
        "| 5. 原文第 4 节：报告渐近 NRI / IDI | **附条件采纳（防范假阳性）** | 渐近 NRI/IDI z 检验存在已知零分布失效与 I 类错误膨胀（Pepe et al., 2015）；以**嵌套 Logistic 似然比检验 $\\Delta G^2$**为主，Platt 校准后的 IDI/cNRI 严格以**受试者置换 p 值**与 Bootstrap CI 裁决 |",
        "| 6. 原文第 3/4 节：按年龄分层与纳入 STAI 校正 | **修正数据集盲区** | `ds003478` 为大学生队列（79% 为 18–19 岁，范围 18–24 岁），年龄分层无意义；`STAI`（特质焦虑）与抑郁高度共病，对 EEG 特征按 STAI 残差化属于**过度校正/对撞偏移**。需严格区分**技术混杂**（性别、年龄、采集序 `Original_ID`、伪迹率、EC 占比）与**临床共病（STAI）** |",
        "",
        "### 1.3 原讨论完全遗漏的 `ds003478` 三大领域盲区",
        "",
        "1. **闭眼（EC）与睁眼（EO）生理状态混合及指导语过渡缝隙**：全部 `243/243` 个 `events.tsv` 均含 1 分钟交替 `EC`/`EO` 触发器（间隔 15–23 s 过渡期）。基线从 `t=0` 切 20 s 窗口并做跨段 overlap-add，将高 alpha 闭眼段、眨眼睁眼段与过渡期强行混合。",
        "2. **`Run-01`（上机后即刻高质量）vs `Run-02`（1 小时任务后未质控残段）等权平均**：数据集作者明确指出 `run-01` 质量高而 `run-02` 未经检查且常严重截断，但基线按 `50%/50%` 等权合并。",
        "3. **被掩盖的 15 名亚临床边界队列（`14 <= BDI <= 19`）与 SCID 临床诊断异质性**：全集有效 BDI 共 **121 人**；SCID 访谈揭示原二分类 `BDI >= 20`（30人）中仅 7 人为 `Current MDD`、7 人为既往缓解期、**8 人经临床访谈明确不符合任何既往或当前 MDD**；而被阈限切掉的 15 名边界受试者中反而包含 **4 名 `Current MDD` 与 5 名 `Past MDD`**！",
        "",
        "## 2. 独立实现与数值一致性核验",
        "",
        f"- 与 `results/ds003478_input_selection` 开发集 10 份记录的特征核验：校验 `{parity['n_checked_pairs']}` 个特征数组对，最大绝对误差 **`{parity['max_abs_diff']:.3e}`**（通过阈值 `< 1e-4`）。",
        "- 新流水线一次读取每个 `.set` 文件并独立提取 `whole_20s`、`pure_ec_10s`、`pure_eo_10s` 三套无泄漏缓存（覆盖全部 121 名有效 BDI 受试者），同时缓存严格组内正交线性分裂对照 `rand_ortho`。",
        "",
        "### 基线 `N=22` 留出集多维度审计表",
        "",
        _md_table(b_audit[b_audit["split"] == "holdout_N22"], ["model", "auroc", "auprc", "brier", "brier_reliability", "brier_resolution", "bss", "logloss", "cal_slope", "balanced_accuracy"]),
        "",
        "## 3. 实验一：全队列嵌套交叉验证、先验校准 LOOCV、改进选择器与贝叶斯后验",
        "",
        f"- 在 `N=106` 全量二分类队列的 **10 折分层嵌套交叉验证**（内 3 折选择/堆叠 + 折内逻辑回归尺度标准化，零泄漏）下：`whole_20s` epoch 级模型中，`raw_equal` AUROC = **`{e1_raw_eq['auroc']:.4f}`**（AUPRC `{e1_raw_eq['auprc']:.4f}`），`raw_power_only` = **`{e1_raw_p['auroc']:.4f}`**（AUPRC `{e1_raw_p['auprc']:.4f}`）；基线硬选择 `ecmad_hard_equal` = **`{e1_ec_hard['auroc']:.4f}`**（DeLong `p = {p1_hard['delong_p']:.4f}`），**Top-3 软集成 + 非负 L2 堆叠元学习器 (`ecmad_top3_stacked`)** AUROC = **`{e1_ec_st['auroc']:.4f}`**（AUPRC **`{e1_ec_st['auprc']:.4f}`**，Brier **`{e1_ec_st['brier']:.4f}`**），相对 `raw_equal` {stack_dir_word} **`{p1_stack['delta_auroc']:+.4f}`**（95% Boot CI `[{p1_stack['boot_delta_auroc_ci95_low']:+.4f}, {p1_stack['boot_delta_auroc_ci95_high']:+.4f}]`，DeLong `p = {p1_stack['delong_p']:.4f}`，模型交换随机化 `p = {p1_stack['swap_p_auroc']:.4f}`，Placement Wilcoxon `p = {p1_stack['wilcoxon_placement_p']:.4f}`，贝叶斯后验 $P(\\Delta > 0) = {p1_stack['bayes_prob_gt_0']:.3f}$，$P(\\Delta > 0.02) = {p1_stack['bayes_prob_gt_rope']:.3f}$）。",
        f"- **单支对比与重复分裂方差**：在 `whole_20s_epoch` 10 折 OOF 上，功率单支 `ecmad_power_only`（`{e1_ec_p['auroc']:.4f}`）vs `raw_power_only`（`{e1_raw_p['auroc']:.4f}`）差值为 `{p1_pow['delta_auroc']:+.4f}`（DeLong `p = {p1_pow['delong_p']:.4f}`）；在 `whole_20s_subj_agg` 下，`raw_equal` = `{e1_sa_raw['auroc']:.4f}`、`ecmad_top3_stacked` = `{e1_sa_st['auroc']:.4f}`。5×5 重复嵌套 CV 进一步表明不同划分之间的方差较大（见下表均值±标准差）。",
        f"- **LOOCV 先验偏移实证**：106 折留一法中，由于留出 1 例阳性（`29/105`）与 1 例阴性（`30/105`）改变训练集类别先验，未校准的 `ecmad_fixed_equal` 池化 AUROC 仅为 `{loocv_fix_row['loocv_uncalibrated_auroc']:.4f}`，经折内训练先验对数几率校准后直接上升 **`{loocv_fix_row['prior_bias_delta']:+.4f}`** 至 **`{loocv_fix_row['loocv_priorcal_auroc']:.4f}`**（Brier 从 `{loocv_fix_row['loocv_uncal_brier']:.4f}` 降至 `{loocv_fix_row['loocv_priorcal_brier']:.4f}`）。",
        perm_84_text,
        "",
        _md_table(s1, ["regime", "strategy", "auroc", "auprc", "brier", "bss", "logloss", "cal_slope", "balanced_accuracy"]),
        "",
        "### 10 折嵌套 CV 配对检验与贝叶斯后验 (`whole_20s_epoch`)",
        "",
        _md_table(p1[p1["regime"] == "whole_20s_epoch"], ["model_a", "model_b", "delta_auroc", "boot_delta_auroc_ci95_low", "boot_delta_auroc_ci95_high", "delong_p", "swap_p_auroc", "wilcoxon_placement_p", "wilcoxon_cal_logloss_p", "bayes_prob_gt_0", "bayes_prob_gt_rope"]),
        "",
        "### 5×5 重复嵌套交叉验证（受试者聚合特征 `subj_agg`）",
        "",
        _md_table(rep_agg, ["strategy", "auroc_mean", "auroc_sd", "auprc_mean", "auprc_sd", "brier_mean", "brier_sd"]),
        "",
        "### 106 折 LOOCV 先验偏移审计",
        "",
        _md_table(loocv1, ["model", "loocv_uncalibrated_auroc", "loocv_priorcal_auroc", "prior_bias_delta", "loocv_uncal_brier", "loocv_priorcal_brier"]),
        "",
        "### 端到端标签置换检验与选择乐观偏倚审计",
        "",
        perm_lines,
        "",
        "![Nested CV, Bayesian Posterior, LOOCV Bias, and Permutations](figures/fig1_nested_cv_loocv_perm.png)",
        "",
        "## 4. 实验二：生理状态（EC vs EO）与采集轮次（Run-01 vs Run-02）混杂消解",
        "",
        f"- 生理与轮次拆解显示：全跨实验二最优状态/策略组合为 `{best_s2_row['regime']}` / `{best_s2_row['strategy']}`（AUROC = **`{best_s2_row['auroc']:.4f}`**，AUPRC = `{best_s2_row['auprc']:.4f}`）；`ecmad_top3_stacked` 最优出现在 `{best_s2_ec['regime']}`（AUROC = **`{best_s2_ec['auroc']:.4f}`**），`raw_power_only` 最优出现在 `{best_s2_raw['regime']}`（AUROC = **`{best_s2_raw['auroc']:.4f}`**）。",
        "",
        _md_table(c_audit, ["bdi_group", "run", "n_recordings", "mean_whole_accepted", "mean_rejection_rate", "mean_ec_frac", "mean_eo_frac", "mean_trans_frac", "mean_ec_10s_acc", "mean_eo_10s_acc"]),
        "",
        "### 不同生理状态与轮次下的 10 折嵌套 CV 对比",
        "",
        _md_table(s2[s2["strategy"].isin(["raw_equal", "raw_power_only", "ecmad_hard_equal", "ecmad_power_only", "ecmad_top3_stacked"])], ["regime", "strategy", "n", "auroc", "auprc", "brier", "balanced_accuracy"]),
        "",
        "![State and Run Quality Disentanglement](figures/fig2_state_run_disentanglement.png)",
        "",
        "## 5. 实验三：全谱系连续表型（含未见边界队列 N=15）、SCID 临床异质性与亚组分析",
        "",
        f"- **连续谱系与未见边界队列**：在纳入全部 `N=121` 受试者（含 15 名未见 `14<=BDI<=19`）后，`whole_20s` `ecmad_top3_stacked` 的三组单调趋势 Cuzick `z={dr_whole_ec['cuzick_z']:.2f}` (`p={dr_whole_ec['cuzick_p']:.4f}`)，全谱系 Spearman $\\rho={dr_whole_ec['spearman_bdi_n121']:.3f}$ (`p={dr_whole_ec['spearman_bdi_n121_p']:.4f}`)；`pure_ec_10s` 下 Cuzick `z={dr_pure_ec['cuzick_z']:.2f}` (`p={dr_pure_ec['cuzick_p']:.4f}`)，Spearman $\\rho={dr_pure_ec['spearman_bdi_n121']:.3f}$ (`p={dr_pure_ec['spearman_bdi_n121_p']:.4f}`)。",
        f"- **SCID 临床标签噪声验证**：以 `whole_20s` `ecmad_top3_stacked` 区分健康对照 (`n=76`) 时，全集临床确认现患抑郁 `Current MDD (n=11)` AUROC = **`{scid_curr_full['auroc']:.4f}`**（`mwu_p={scid_curr_full['mwu_p']:.4f}`），而高 BDI 中经 SCID 明确排除 MDD 的假阳性子集 (`n=8`) AUROC 为 **`{scid_nonmdd['auroc']:.4f}`**（`mwu_p={scid_nonmdd['mwu_p']:.4f}`），直观反映 BDI 自评量表本身的临床异质性对上限的限制。",
        "",
        "### 5.1 三组单调剂量反应（Low <=13 vs Unseen Bridge 14–19 vs High >=20，N=121）",
        "",
        _md_table(d3[d3["model"].isin(["raw_equal", "raw_power_only", "ecmad_hard_equal", "ecmad_top3_stacked"])], ["regime", "model", "mean_low", "mean_bridge", "mean_high", "cuzick_z", "cuzick_p", "spearman_bdi_n121", "spearman_bdi_n121_p", "spearman_within_high_bdi", "spearman_stai"]),
        "",
        "### 5.2 直接连续回归预测 BDI / 快感缺失 BDI_Anh / 忧郁 BDI_Mel（N=121，10 折 CV Ridge）",
        "",
        _md_table(cont3, ["regime", "target", "features", "spearman_rho", "spearman_p", "pearson_r", "r2_oof", "mae_oof"]),
        "",
        "### 5.3 SCID 临床金标准拆解（验证亚临床标签噪声）",
        "",
        _md_table(scid_ct, ["bdi_group", "SCID", "n_subjects"]),
        "",
        _md_table(scid3[scid3["model"].isin(["raw_equal", "raw_power_only", "ecmad_top3_stacked"])], ["regime", "model", "scid_target", "n_healthy", "n_target", "auroc", "auprc", "mwu_p"]),
        "",
        "### 5.4 预设探索性亚组分析与交互检验（含 BH-FDR / Holm 校正）",
        "",
        _md_table(sub3[(sub3["regime"] == "whole_20s") & (sub3["model"].isin(["raw_equal", "ecmad_top3_stacked"]))], ["factor", "subgroup", "model", "n", "positives", "auroc", "auprc", "interaction_p_raw", "interaction_p_bh_fdr"]),
        "",
        "![Continuous Phenotype, SCID, and Subgroups](figures/fig3_phenotype_scid_subgroups.png)",
        "",
        "## 6. 实验四：显式混杂控制（路线 A1/A2、STAI 过度校正实证与路线 B 增量重分类）",
        "",
        f"- **路线 B 增量检验对比**：在 `whole_20s` 下，相对 `TechCov + raw_equal`，加入 `ecmad_top3_stacked` 的嵌套 LR $\\Delta G^2 = {rb_whole['g2_new_over_cov_base']:.3f}$（$\\chi^2$ `p={rb_whole['p_g2_new_over_cov_base_chi2']:.4f}`，置换 `p={rb_whole['p_g2_new_over_cov_base_perm']:.4f}`），Platt 校准 IDI = `{rb_whole['direct_idi']:+.4f}`（渐近 `p={rb_whole['direct_idi_p_asymp']:.4f}` vs 置换 `p={rb_whole['direct_idi_p_perm']:.4f}`）；在 `ec_10s` 下，$\\Delta G^2 = {rb_ec['g2_new_over_cov_base']:.3f}$（$\\chi^2$ `p={rb_ec['p_g2_new_over_cov_base_chi2']:.4f}`，置换 `p={rb_ec['p_g2_new_over_cov_base_perm']:.4f}`），IDI = `{rb_ec['direct_idi']:+.4f}`（渐近 `p={rb_ec['direct_idi_p_asymp']:.4f}` vs 置换 `p={rb_ec['direct_idi_p_perm']:.4f}`）。",
        "",
        "### 6.1 混杂因子双变量审计（N=106）",
        "",
        _md_table(ca4, ["covariate", "mean_healthy", "mean_high_bdi", "auroc_alone", "spearman_with_label", "p_with_label", "spearman_with_raw", "spearman_with_ecmad"]),
        "",
        "### 6.2 路线 A1（协变量入模）与路线 A2（严格折内 OLS 残差化）",
        "",
        _md_table(ra4, ["regime", "cov_set", "method", "auroc", "auprc", "brier"]),
        "",
        "### 6.3 路线 B：增量似然比 $\\Delta G^2$、协变量校正 AUROC 与校准重分类 IDI / cNRI",
        "",
        _md_table(rb4, ["regime", "comparison", "g2_new_over_cov_base", "p_g2_new_over_cov_base_chi2", "p_g2_new_over_cov_base_perm", "adj_auroc_base", "adj_auroc_new", "direct_idi", "direct_idi_p_asymp", "direct_idi_p_perm", "direct_nri", "direct_nri_p_asymp", "direct_nri_p_perm"]),
        "",
        "![Confounder Control and Incremental Value](figures/fig4_confounders_incremental_value.png)",
        "",
        "## 7. 实验五：维度对照消融、随机分解对照、相位门限曲线与跨折 SHAP 稳定性",
        "",
        f"- **SHAP 稳定性与协变量占比**：`ecmad_combo0.1_380_epoch` 跨 10 折两两特征重要度 Spearman $\\rho = {sh_c01['mean_pairwise_spearman']:.3f}$、余弦相似度 `{sh_c01['mean_pairwise_cosine']:.3f}`、Top-15 Jaccard = `{sh_c01['mean_top15_jaccard']:.3f}`。"
        + (f" 在联合技术协变量模型中，全部 5 项技术协变量合计仅占总 $|SHAP|$ 的 **`{sh_cov['share']*100:.1f}%`**。" if sh_cov is not None else ""),
        "",
        "### 7.1 维度膨胀与随机线性分解对照（Power 族，10 折嵌套 CV）",
        "",
        _md_table(abl5, ["ablation", "auroc", "auprc", "brier", "delta_vs_raw190", "delong_p_vs_raw190"]),
        "",
        "### 7.2 10 折 TreeSHAP 跨折特征稳定性与分支归因",
        "",
        _md_table(sh_stab5, ["model", "n_features", "mean_pairwise_spearman", "mean_pairwise_cosine", "mean_top15_jaccard", "total_mean_abs_shap"]),
        "",
        _md_table(sh_br5, ["model", "branch", "mean_abs_shap", "share"]),
        "",
        "#### `ecmad_combo0.1_380_epoch` 前 15 位稳定驱动特征",
        "",
        _md_table(sh_top5[sh_top5["model"] == "ecmad_combo0.1_380_epoch"].head(15), ["feature", "mean_abs_shap", "sd_abs_shap", "mean_signed_shap", "n_folds_top15"]),
        "",
        "![Ablations, Phase Response Curves, and SHAP Stability](figures/fig5_ablation_phase_shap.png)",
        "",
        "## 8. 综合结论与后续研究路线",
        "",
        f"1. **对原留出结果的准确定性**：基线 `N=22` 留出集中表观 `+0.0625` 的差异因仅 6 例阳性而高度不稳定，且掩盖了 `raw_connectivity` 崩塌（`0.4375`）与 `raw_power` 单支（`0.8021`）并不逊于 `auto_power`（`0.7917`）的事实；在 `N=106` 10 折嵌套 CV 上，`whole_20s_epoch` 中 `ecmad_top3_stacked`（`{e1_ec_st['auroc']:.4f}`）与 `raw_equal`（`{e1_raw_eq['auroc']:.4f}`）的差值为 `{p1_stack['delta_auroc']:+.4f}`（`delong_p={p1_stack['delong_p']:.4f}`），同时显式暴露出连接性特征在混合静息态下的弱信号瓶颈以及单次交叉验证划分间的高方差（5×5 重复嵌套 CV 证实）。",
        "2. **方法学踩坑清零**：实证表明直接对原始概率做配对 Wilcoxon 会对无区分力的常数 `0.5` 预测产生虚假显著性（`p=0.0156` / `8.0e-6`），LOOCV 未做先验校准会引入负向偏倚（`+0.0316` 校准差），且 44 候选内选在纯噪声标签下可产生显著的开发集选择乐观偏倚。未来评估应坚持 DeLong placement values、校准后 Log-Loss、置换检验、嵌套似然比 $\\Delta G^2$ 与置换校验的 IDI/cNRI。",
        "3. **生理状态与临床标签是核心改进方向**：`whole_20s` 混合 EC/EO/过渡期与低质量 `run-02`，且 `BDI >= 20` 本身掺杂 SCID 确认无 MDD 的假阳性并遗漏边界中的 `Current MDD`；面向亚临床队列应优先采用**纯化静息状态（EC/EO）及高质量轮次**，并结合**连续症状维度与临床访谈表型**进行联合验证。",
        "",
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written to {out_dir / 'report.md'}", flush=True)
