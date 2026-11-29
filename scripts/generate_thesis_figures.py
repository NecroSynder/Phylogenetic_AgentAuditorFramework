#!/usr/bin/env python3
"""
================================================================================
THESIS DATA-SCIENCE PIPELINE & PUBLICATION FIGURE GENERATOR (N = 45 EMPIRICAL)
================================================================================
Reads frozen Stage A + Stage B empirical artifacts under `data_empirical/` and
produces in `data_empirical/05_thesis_figures/`:
  1. Tidy Master Datasets (Data-Science Ready):
       - tidy_dataset_level.csv        (45 rows: manifest + Stage A + Stage B)
       - tidy_node_level.csv           (6,597 rows: 2,199 nodes x 3 auditors)
       - phyloformer_false_confidence_catalog.csv (all masked & unmasked FC nodes)
  2. Publication-Grade 300-DPI PNG + Vector PDF Figures (Macro -> Micro -> Phyloformer):
       - fig1_stageA_holistic_overview.{png,pdf}
       - fig2_stressor_failure_heatmap.{png,pdf}
       - fig3_stageB_agent_vs_baselines.{png,pdf}
       - fig4_per_dataset_drilldown_and_scalability.{png,pdf}
       - fig5_verification_gate_and_error_anatomy.{png,pdf}
       - fig6_tree_tanglegram_and_biologist_audit.{png,pdf}
       - fig7_phyloformer_deep_dive.{png,pdf}
  3. Copy-Paste Booktabs LaTeX Tables:
       - tables_latex.tex
"""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection
import numpy as np
import pandas as pd
import seaborn as sns
from ete3 import Tree

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data_empirical"
STAT_DIR = DATA_ROOT / "04_audit_reports" / "statistical_comparisons"
OUT_DIR = DATA_ROOT / "05_thesis_figures"

# Publication colorblind-safe palette (Okabe-Ito inspired)
PALETTE = {
    "Proposed_4State_Agent": "#0072B2",    # Deep blue
    "Baseline1_ZeroShot_LLM": "#D55E00",   # Vermilion / orange-red
    "Baseline2_Generic_Agent": "#E69F00",  # Amber / gold
    "Phyloformer": "#CC3311",              # Crimson
    "Fusang": "#EE7733",                   # Orange
    "IQ-TREE2": "#0077BB",                 # Blue
    "RAxML-NG": "#009988",                 # Teal
    "FastTree2": "#888888",                # Neutral gray
    "tier1": "#009E73",
    "tier2": "#0072B2",
    "tier3": "#CC79A7",
    "CONCORDANT": "#1B9E77",
    "DISCORDANT_LOW_SUPPORT": "#E69F00",
    "FALSE_CONFIDENCE_ERROR": "#D62728",
}

STRESSORS = ["LBA", "INDEL_GAP", "SHORT_BRANCH_HOMOPLASY", "RECOMBINATION"]
STRESSOR_LABELS = {
    "LBA": "Long-Branch\nAttraction (LBA)",
    "INDEL_GAP": "Indel & Gap\nDensity",
    "SHORT_BRANCH_HOMOPLASY": "Short-Branch\nHomoplasy",
    "RECOMBINATION": "Localized\nRecombination",
}


def setup_pub_style() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.labelweight": "bold",
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 9.2,
        "figure.titlesize": 13.5,
        "figure.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.alpha": 0.30,
        "savefig.bbox": "tight",
        "savefig.dpi": 300,
    })


def save_fig(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[+] Saved {stem}.png & .pdf")


# ==============================================================================
# STEP 1: BUILD TIDY DATA-SCIENTIST CSVs
# ==============================================================================

def build_tidy_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    manifest_raw = json.loads((DATA_ROOT / "empirical_manifest.json").read_text())["datasets"]
    meta_df = pd.DataFrame(manifest_raw)
    meta_df["stressors_str"] = meta_df["expected_stressors"].apply(lambda x: ";".join(x))
    for st in STRESSORS:
        meta_df[f"has_{st}"] = meta_df["expected_stressors"].apply(lambda x: st in x)

    stage_a = pd.read_csv(STAT_DIR / "stage_a_model_metrics.tsv", sep="\t")
    stage_b = pd.read_csv(STAT_DIR / "master_benchmark_metrics_table.tsv", sep="\t")

    # Join manifest into Stage A and Stage B
    meta_cols = [
        "dataset_id", "tier_group", "sequence_alphabet", "target_neural_model",
        "n_taxa", "seq_len", "cell_gap_pct", "stressors_str",
        "has_LBA", "has_INDEL_GAP", "has_SHORT_BRANCH_HOMOPLASY", "has_RECOMBINATION",
    ]
    stage_a_full = stage_a.merge(meta_df[meta_cols], on=["dataset_id", "tier_group"], how="left")
    stage_b_full = stage_b.merge(meta_df[meta_cols], on="dataset_id", how="left")

    # Build wide dataset-level master table (45 rows)
    wide = meta_df[meta_cols].copy()
    for m_col, prefix in [("IQ-TREE2", "iq"), ("RAxML-NG", "rx"), ("FastTree2", "ft")]:
        sub = stage_a[stage_a["target_model"] == m_col][[
            "dataset_id", "rf_norm", "fci_global", "fci_conditional",
            "rf_norm_unmasked", "fci_global_unmasked", "fci_conditional_unmasked",
            "false_confidence_nodes_count", "false_confidence_nodes_count_unmasked",
        ]].rename(columns={
            "rf_norm": f"{prefix}_rf_masked",
            "fci_global": f"{prefix}_fci_g_masked",
            "fci_conditional": f"{prefix}_fci_c_masked",
            "rf_norm_unmasked": f"{prefix}_rf_unmasked",
            "fci_global_unmasked": f"{prefix}_fci_g_unmasked",
            "fci_conditional_unmasked": f"{prefix}_fci_c_unmasked",
            "false_confidence_nodes_count": f"{prefix}_fc_nodes_masked",
            "false_confidence_nodes_count_unmasked": f"{prefix}_fc_nodes_unmasked",
        })
        wide = wide.merge(sub, on="dataset_id", how="left")

    neural_a = stage_a[stage_a["target_model"].isin(["Fusang", "Phyloformer"])][[
        "dataset_id", "total_internal_nodes", "rf_norm", "fci_global", "fci_conditional",
        "rf_norm_unmasked", "fci_global_unmasked", "fci_conditional_unmasked",
        "false_confidence_nodes_count", "false_confidence_nodes_count_unmasked",
    ]].rename(columns={
        "rf_norm": "neural_rf_masked",
        "fci_global": "neural_fci_g_masked",
        "fci_conditional": "neural_fci_c_masked",
        "rf_norm_unmasked": "neural_rf_unmasked",
        "fci_global_unmasked": "neural_fci_g_unmasked",
        "fci_conditional_unmasked": "neural_fci_c_unmasked",
        "false_confidence_nodes_count": "neural_fc_nodes_masked",
        "false_confidence_nodes_count_unmasked": "neural_fc_nodes_unmasked",
    })
    wide = wide.merge(neural_a, on="dataset_id", how="left")

    for method, pfx in [
        ("Proposed_4State_Agent", "prop"),
        ("Baseline1_ZeroShot_LLM", "b1"),
        ("Baseline2_Generic_Agent", "b2"),
    ]:
        sb = stage_b[stage_b["auditor_method"] == method][[
            "dataset_id", "pre_gate_ccvr", "ccvr", "bsf", "lcr",
            "mean_feature_f1", "mean_ig", "mean_fgs", "edr",
            "mean_g_node", "g_tree",
            "total_hallucination_retries_triggered", "gate_rescued_nodes_count",
        ]].rename(columns={
            "pre_gate_ccvr": f"{pfx}_pre_gate_ccvr",
            "ccvr": f"{pfx}_ccvr",
            "bsf": f"{pfx}_bsf",
            "lcr": f"{pfx}_lcr",
            "mean_feature_f1": f"{pfx}_f1",
            "mean_ig": f"{pfx}_ig",
            "mean_fgs": f"{pfx}_fgs",
            "edr": f"{pfx}_edr",
            "mean_g_node": f"{pfx}_g_node",
            "g_tree": f"{pfx}_g_tree",
            "total_hallucination_retries_triggered": f"{pfx}_retries",
            "gate_rescued_nodes_count": f"{pfx}_gate_rescued",
        })
        wide = wide.merge(sb, on="dataset_id", how="left")

    # Build node-level tidy table (6,597 rows) + Phyloformer FC catalog
    node_rows: list[dict] = []
    pf_fc_rows: list[dict] = []
    meta_lookup = {d["dataset_id"]: d for d in manifest_raw}

    # For unmasked FC detection on Phyloformer, also compute exact unmasked splits against T_true_rooted.nwk
    unmasked_true_splits: dict[str, set[frozenset[str]]] = {}
    for d in manifest_raw:
        if d["target_neural_model"] == "Phyloformer":
            did, tier = d["dataset_id"], d["tier_group"]
            t_true = Tree((DATA_ROOT / "02_ground_truths" / tier / did / "T_true_rooted.nwk").read_text().strip(), format=1)
            unmasked_true_splits[did] = {
                frozenset(n.get_leaf_names())
                for n in t_true.traverse()
                if not n.is_leaf() and not n.is_root()
            }

    for _, row in stage_b.iterrows():
        did = row["dataset_id"]
        method = row["auditor_method"]
        t_mod = row["target_model"]
        m_info = meta_lookup[did]
        rep_path = PROJECT_ROOT / row["report_json_path"]
        rep = json.loads(rep_path.read_text())

        for n in rep["node_audits"]:
            eq = n["explanation_quality_vector"]
            dfm = n["diagnosed_failure_mode"]
            clade = frozenset(n["predicted_clade_taxa"])
            sup = float(n["model_support_pct"])
            in_true_unmasked = (
                clade in unmasked_true_splits[did]
                if (t_mod == "Phyloformer" and did in unmasked_true_splits)
                else None
            )
            unmasked_fc = bool(
                in_true_unmasked is False and sup >= 85.0
            )
            node_rec = {
                "dataset_id": did,
                "tier_group": m_info["tier_group"],
                "target_model": t_mod,
                "auditor_method": method,
                "node_id": n["node_id"],
                "clade_size": len(clade),
                "model_support_pct": sup,
                "topological_status": n["topological_status"],
                "in_true_unmasked": in_true_unmasked,
                "is_unmasked_false_confidence": unmasked_fc,
                "primary_stressor": dfm["primary_stressor"],
                "lba_branch_ratio": float(dfm.get("lba_branch_ratio", 0.0)),
                "local_gap_density_pct": float(dfm.get("local_gap_density_pct", 0.0)),
                "ccvr_local": float(eq["ccvr_local"]),
                "pre_gate_ccvr_local": eq.get("pre_gate_ccvr_local"),
                "bsf_local": int(eq["bsf_local"]),
                "feature_f1": float(eq["feature_f1"]),
                "information_gain_ig": float(eq["information_gain_ig"]),
                "faithfulness_fgs": float(eq["faithfulness_fgs"]),
                "verification_retries": int(eq["verification_retries"]),
                "node_goodness_score": float(n["node_goodness_score"]),
                "n_mutations_cited": len(n.get("causal_sequence_evidence", [])),
            }
            node_rows.append(node_rec)

            if method == "Proposed_4State_Agent" and t_mod == "Phyloformer" and (
                n["topological_status"] == "FALSE_CONFIDENCE_ERROR" or unmasked_fc
            ):
                top_muts = ", ".join(
                    f"{m['ancestral_state']}{m['site_coordinate']}{m['derived_state']}(CI={m['consistency_index_ci']:.2f})"
                    for m in n.get("causal_sequence_evidence", [])[:4]
                )
                pf_fc_rows.append({
                    "dataset_id": did,
                    "tier_group": m_info["tier_group"],
                    "node_id": n["node_id"],
                    "masked_fc": n["topological_status"] == "FALSE_CONFIDENCE_ERROR",
                    "unmasked_fc": unmasked_fc,
                    "support_pct": sup,
                    "clade_size": len(clade),
                    "expected_stressors": ";".join(m_info["expected_stressors"]),
                    "diagnosed_stressor": dfm["primary_stressor"],
                    "lba_branch_ratio": float(dfm.get("lba_branch_ratio", 0.0)),
                    "local_gap_density_pct": float(dfm.get("local_gap_density_pct", 0.0)),
                    "top_verified_mutations": top_muts,
                    "agent_explanation": dfm["agent_causal_explanation"],
                })

    node_df = pd.DataFrame(node_rows)
    pf_fc_df = pd.DataFrame(pf_fc_rows).sort_values(
        ["masked_fc", "support_pct", "lba_branch_ratio"], ascending=[False, False, False]
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wide.to_csv(OUT_DIR / "tidy_dataset_level.csv", index=False)
    node_df.to_csv(OUT_DIR / "tidy_node_level.csv", index=False)
    pf_fc_df.to_csv(OUT_DIR / "phyloformer_false_confidence_catalog.csv", index=False)
    print(f"[+] Exported tidy CSVs: dataset_level ({len(wide)} rows), node_level ({len(node_df)} rows), pf_fc_catalog ({len(pf_fc_df)} rows)")
    return stage_a_full, stage_b_full, wide, node_df, pf_fc_df


# ==============================================================================
# FIGURE 1: STAGE A HOLISTIC OVERVIEW (NEURAL vs CLASSICAL ML)
# ==============================================================================

def make_fig1_stageA_overview(stage_a: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    fig.suptitle(
        "Figure 1: Stage A Empirical Failure Mapping — Deep-Learning vs. Classical ML (N = 45, B = 100)",
        y=0.99,
    )

    aa = stage_a[stage_a["sequence_alphabet"] == "AA"].copy()
    dna = stage_a[stage_a["sequence_alphabet"] == "DNA"].copy()
    aa_order = ["Phyloformer", "IQ-TREE2", "RAxML-NG", "FastTree2"]
    dna_order = ["Fusang", "IQ-TREE2", "RAxML-NG", "FastTree2"]

    # Panel A: AA Masked & Unmasked RF_norm
    ax = axes[0, 0]
    aa_rf_m = aa.melt(
        id_vars=["dataset_id", "target_model"],
        value_vars=["rf_norm", "rf_norm_unmasked"],
        var_name="Eval",
        value_name="RF_norm",
    )
    aa_rf_m["Eval"] = aa_rf_m["Eval"].map({"rf_norm": "Masked (UFBoot≥95%)", "rf_norm_unmasked": "Unmasked (Full Published)"})
    sns.boxplot(
        data=aa_rf_m, x="target_model", y="RF_norm", hue="Eval", order=aa_order,
        palette=["#4C72B0", "#C44E52"], width=0.62, fliersize=3, ax=ax,
    )
    ax.set_title("A. Protein Alignments (n = 26): Topological Error (RF_norm)")
    ax.set_xlabel("")
    ax.set_ylabel("Normalized Robinson-Foulds Distance")
    ax.set_ylim(-0.04, 1.15)
    ax.annotate("Masked: p_FDR = 0.0005–0.0099***\nUnmasked: ~equal to ML (p_FDR > 0.33)",
                xy=(-0.42, 1.01), fontsize=8.4, color="#333333",
                bbox=dict(boxstyle="round,pad=0.3", fc="#F7F7F7", ec="#CCCCCC"))
    ax.legend(title="", loc="upper right", frameon=True)

    # Panel B: AA Unmasked FCI_global & FCI_cond (Calibration Decoupling!)
    ax = axes[0, 1]
    aa_fci = aa.melt(
        id_vars=["dataset_id", "target_model"],
        value_vars=["fci_global_unmasked", "fci_conditional_unmasked"],
        var_name="Metric",
        value_name="FCI",
    )
    aa_fci["Metric"] = aa_fci["Metric"].map({
        "fci_global_unmasked": "FCI_global (Unmasked)",
        "fci_conditional_unmasked": "FCI_cond (Unmasked)",
    })
    sns.barplot(
        data=aa_fci, x="target_model", y="FCI", hue="Metric", order=aa_order,
        palette=["#CC3311", "#EE99AA"], errorbar=("ci", 95), capsize=0.12, ax=ax,
    )
    ax.set_title("B. Protein (n = 26): Unmasked False-Confidence Index (τ = 85%)")
    ax.set_xlabel("")
    ax.set_ylabel("Mean False-Confidence Index (95% CI)")
    ax.set_ylim(0, 0.145)
    # Significance bracket Phyloformer vs IQ-TREE2 & RAxML-NG
    ax.plot([0.15, 0.15, 1.15, 1.15], [0.108, 0.114, 0.114, 0.108], lw=1.2, c="#222222")
    ax.text(0.65, 0.116, "p_FDR = 0.015*", ha="center", fontsize=8.5, fontweight="bold")
    ax.plot([0.15, 0.15, 2.15, 2.15], [0.126, 0.132, 0.132, 0.126], lw=1.2, c="#222222")
    ax.text(1.15, 0.134, "p_FDR = 0.0099** (vs. RAxML-NG)", ha="center", fontsize=8.5, fontweight="bold")
    ax.legend(title="", loc="upper right", frameon=True)

    # Panel C: DNA Masked & Unmasked RF_norm + Tier 3 Highlight
    ax = axes[1, 0]
    dna_rf_m = dna.melt(
        id_vars=["dataset_id", "target_model", "tier_group"],
        value_vars=["rf_norm", "rf_norm_unmasked"],
        var_name="Eval",
        value_name="RF_norm",
    )
    dna_rf_m["Eval"] = dna_rf_m["Eval"].map({"rf_norm": "Masked (UFBoot≥95%)", "rf_norm_unmasked": "Unmasked (Full Published)"})
    sns.boxplot(
        data=dna_rf_m, x="target_model", y="RF_norm", hue="Eval", order=dna_order,
        palette=["#EE7733", "#882255"], width=0.62, fliersize=3, ax=ax,
    )
    ax.set_title("C. DNA Alignments (n = 19): Topological Error (RF_norm)")
    ax.set_xlabel("")
    ax.set_ylabel("Normalized Robinson-Foulds Distance")
    ax.set_ylim(-0.04, 1.12)
    ax.annotate("All DNA Masked: p_FDR = 0.003** (all 3 ML)\nTier 3 DNA Unmasked (8/8 worse):\n0.605 vs 0.401–0.433 (p_FDR = 0.028*)",
                xy=(0.05, 0.85), fontsize=8.4, color="#333333",
                bbox=dict(boxstyle="round,pad=0.3", fc="#FFF7EE", ec="#EE7733"))
    ax.legend(title="", loc="upper right", frameon=True)

    # Panel D: Total False-Confidence Nodes (>=85% on Erroneous Splits)
    ax = axes[1, 1]
    fc_summary = []
    for mol, sub, order in [("AA (n=26)", aa, aa_order), ("DNA (n=19)", dna, dna_order)]:
        for m in order:
            ms = sub[sub["target_model"] == m]
            fc_summary.append({
                "Group": f"{mol}\n{m}",
                "Model": m,
                "Masked FC": int(ms["false_confidence_nodes_count"].sum()),
                "Unmasked FC": int(ms["false_confidence_nodes_count_unmasked"].sum()),
            })
    fc_df = pd.DataFrame(fc_summary)
    x = np.arange(len(fc_df))
    w = 0.38
    b1 = ax.bar(x - w / 2, fc_df["Unmasked FC"], width=w, label="Unmasked FC Nodes (Full Published)",
                color=[PALETTE[m] for m in fc_df["Model"]], alpha=0.88, edgecolor="#222222", lw=0.6)
    b2 = ax.bar(x + w / 2, fc_df["Masked FC"], width=w, label="Masked FC Nodes (UFBoot ≥ 95%)",
                color=[PALETTE[m] for m in fc_df["Model"]], alpha=0.40, hatch="//", edgecolor="#222222", lw=0.6)
    for rect in b1:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 1.0, f"{int(h)}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for rect in b2:
        h = rect.get_height()
        if h > 0:
            ax.text(rect.get_x() + rect.get_width() / 2, h + 1.0, f"{int(h)}", ha="center", va="bottom", fontsize=8.0)
    ax.axvline(3.5, color="#666666", ls="--", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("Phyloformer", "Phylo-\nformer") for m in fc_df["Model"]], fontsize=8.8)
    ax.text(1.5, 60, "Protein / AA (K = 1,622 nodes)", ha="center", fontweight="bold", fontsize=9.2, color="#444444")
    ax.text(5.5, 25, "DNA (K = 577 nodes)", ha="center", fontweight="bold", fontsize=9.2, color="#444444")
    ax.set_title("D. Total Overconfident Erroneous Splits (≥ 85% Bootstrap Support)")
    ax.set_ylabel("Total False-Confidence Nodes")
    ax.set_ylim(0, 66)
    ax.legend(loc="upper right", frameon=True, fontsize=8.3)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_fig(fig, "fig1_stageA_holistic_overview")


# ==============================================================================
# FIGURE 2: STRESSOR x MODEL FAILURE-BOUNDARY HEATMAP (RQ3)
# ==============================================================================

def make_fig2_stressor_heatmap(stage_a: pd.DataFrame) -> None:
    cols_spec = [
        ("Phyloformer\n(AA)", "AA", "Phyloformer"),
        ("IQ-TREE2\n(AA)", "AA", "IQ-TREE2"),
        ("RAxML-NG\n(AA)", "AA", "RAxML-NG"),
        ("Fusang\n(DNA)", "DNA", "Fusang"),
        ("IQ-TREE2\n(DNA)", "DNA", "IQ-TREE2"),
        ("RAxML-NG\n(DNA)", "DNA", "RAxML-NG"),
    ]
    rf_mat = np.zeros((len(STRESSORS), len(cols_spec)))
    fci_mat = np.zeros((len(STRESSORS), len(cols_spec)))
    rf_annot = np.empty((len(STRESSORS), len(cols_spec)), dtype=object)
    fci_annot = np.empty((len(STRESSORS), len(cols_spec)), dtype=object)

    for i, st in enumerate(STRESSORS):
        sub_st = stage_a[stage_a[f"has_{st}"]]
        for j, (_, alpha, mod) in enumerate(cols_spec):
            s = sub_st[(sub_st["sequence_alphabet"] == alpha) & (sub_st["target_model"] == mod)]
            n_ds = s["dataset_id"].nunique()
            rf_u = s["rf_norm_unmasked"].mean()
            rf_m = s["rf_norm"].mean()
            fci_g = s["fci_global_unmasked"].mean()
            fc_u = int(s["false_confidence_nodes_count_unmasked"].sum())
            fc_m = int(s["false_confidence_nodes_count"].sum())
            rf_mat[i, j] = rf_u
            fci_mat[i, j] = fci_g * 100.0
            rf_annot[i, j] = f"{rf_u:.3f}\n(m:{rf_m:.2f})\nn={n_ds}"
            fci_annot[i, j] = f"{fci_g*100:.2f}%\n({fc_u}u / {fc_m}m)"

    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.7), gridspec_kw={"wspace": 0.30})
    fig.suptitle(
        "Figure 2: Empirical Failure-Boundary Heatmap Across All Four Evolutionary Stressors (Stage A, N = 45)",
        y=1.01,
    )
    row_labels = [STRESSOR_LABELS[s] for s in STRESSORS]
    col_labels = [c[0] for c in cols_spec]

    sns.heatmap(
        rf_mat, annot=rf_annot, fmt="", cmap="YlOrRd", vmin=0.30, vmax=0.66,
        xticklabels=col_labels, yticklabels=row_labels, linewidths=0.8, linecolor="white",
        cbar_kws={"label": "Mean Unmasked RF_norm"}, ax=axes[0], annot_kws={"fontsize": 8.6},
    )
    axes[0].axvline(3, color="#111111", lw=2.2)
    axes[0].set_title("A. Topological Error: Unmasked RF_norm (Masked m)", fontsize=10.5)
    axes[0].tick_params(axis="y", rotation=0)

    sns.heatmap(
        fci_mat, annot=fci_annot, fmt="", cmap="PuRd", vmin=0.0, vmax=12.0,
        xticklabels=col_labels, yticklabels=row_labels, linewidths=0.8, linecolor="white",
        cbar_kws={"label": "Mean Unmasked FCI_global (%)"}, ax=axes[1], annot_kws={"fontsize": 8.6},
    )
    axes[1].axvline(3, color="#111111", lw=2.2)
    axes[1].set_title("B. False-Confidence Rate: Unmasked FCI_global % (u / m FC)", fontsize=10.5)
    axes[1].tick_params(axis="y", rotation=0)

    fig.subplots_adjust(top=0.88, bottom=0.16, left=0.12, right=0.96, wspace=0.34)
    save_fig(fig, "fig2_stressor_failure_heatmap")


# ==============================================================================
# FIGURE 3: STAGE B HERO CHART (PROPOSED AGENT vs BASELINES 1 & 2)
# ==============================================================================

def make_fig3_stageB_hero(stage_b: pd.DataFrame) -> None:
    metrics = [
        ("ccvr", "CCVR\n(Target ≥0.90)"),
        ("mean_feature_f1", "Feature\nF1"),
        ("mean_ig", "Bayesian\nIG"),
        ("mean_fgs", "Faithfulness\n(FGS)"),
        ("bsf", "Support\nFidelity (BSF)"),
        ("lcr", "Logical\nConsist. (LCR)"),
        ("edr", "Error Detect.\n(EDR)"),
        ("g_tree", "Unified Tree\nGoodness (G_tree)"),
    ]
    methods = [
        ("Proposed_4State_Agent", "Proposed 4-State Verification-Gated Agent"),
        ("Baseline1_ZeroShot_LLM", "Baseline 1: Zero-Shot LLM (No Tools)"),
        ("Baseline2_Generic_Agent", "Baseline 2: Generic Window Agent"),
    ]
    sig_notes = {
        "ccvr": "*** / ***",
        "mean_feature_f1": "*** / ***",
        "mean_ig": "*** / ***",
        "mean_fgs": "*** / ***",
        "bsf": "*** / †",
        "lcr": "† / ns",
        "edr": "* / ns",
        "g_tree": "*** / ***",
    }

    fig, ax = plt.subplots(figsize=(14.0, 6.0))
    x = np.arange(len(metrics))
    width = 0.25

    for idx, (m_key, m_label) in enumerate(methods):
        sub = stage_b[stage_b["auditor_method"] == m_key]
        means = [sub[col].mean() for col, _ in metrics]
        stds = [sub[col].std(ddof=1) / np.sqrt(len(sub)) * 1.96 for col, _ in metrics]  # 95% CI
        offset = (idx - 1) * width
        bars = ax.bar(
            x + offset, means, width=width, yerr=stds, capsize=3.5,
            label=m_label, color=PALETTE[m_key], edgecolor="#222222", lw=0.7, alpha=0.92,
            error_kw={"lw": 1.1, "ecolor": "#333333"},
        )
        for rect, val in zip(bars, means):
            y_txt = min(val + 0.025, 1.03) if val > 0.08 else val + 0.018
            lbl = f"{val:.3f}" if val < 0.05 else f"{val:.2f}"
            ax.text(
                rect.get_x() + rect.get_width() / 2, y_txt, lbl,
                ha="center", va="bottom", fontsize=7.8, fontweight="bold" if idx == 0 else "normal",
                color="#111111",
            )

    # Proposal 0.90 target reference line
    ax.axhline(0.90, color="#009E73", ls="--", lw=1.2, alpha=0.85, label="Proposal Quantitative Target (0.90)")

    # BH-FDR Significance strip along the top
    for i, (col, _) in enumerate(metrics):
        ax.text(
            i, 1.115, f"vs B1 / B2:\n{sig_notes[col]}", ha="center", va="center",
            fontsize=8.0, color="#222222",
            bbox=dict(boxstyle="round,pad=0.22", fc="#F2F6FA" if "***" in sig_notes[col] else "#F8F8F8", ec="#CCCCCC"),
        )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metrics], fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Mean Score Across N = 45 Empirical Datasets (± 95% CI)")
    ax.set_ylim(0, 1.21)
    ax.set_title(
        "Figure 3: Stage B Grounding & Faithfulness Benchmark — Identical Qwen3-14B Backbone (N = 45, K = 2,199 Nodes)",
        pad=12,
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=True, fontsize=9.2)
    ax.text(
        0.0, -0.26,
        "BH-FDR α = 0.05 (Wilcoxon/McNemar): *** p < 0.001, * p < 0.05 (Proposed higher); ns = non-significant; † = Baseline higher by ~1.3% (LCR vs B1; pooled BSF vs B2).",
        transform=ax.transAxes, fontsize=8.3, color="#444444", style="italic",
    )

    fig.tight_layout()
    save_fig(fig, "fig3_stageB_agent_vs_baselines")


# ==============================================================================
# FIGURE 4: PER-DATASET DRILL-DOWN (ALL 45 TAXA PANELS) & SCALABILITY
# ==============================================================================

def make_fig4_drilldown_scalability(wide: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(15.5, 11.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1.0], height_ratios=[1, 1], wspace=0.26, hspace=0.30)
    ax_left = fig.add_subplot(gs[:, 0])
    ax_tr = fig.add_subplot(gs[0, 1])
    ax_br = fig.add_subplot(gs[1, 1])

    fig.suptitle(
        "Figure 4: Dataset-by-Dataset Empirical Drill-Down & Taxon-Scale Generalization (N = 13 to N = 138 Taxa)",
        y=0.985,
    )

    # Sort neatly by tier and dataset_id (reversed for top-down horizontal plot)
    import re as _re
    w_ord = wide.sort_values(["tier_group", "dataset_id"], ascending=[True, True]).reset_index(drop=True)
    y = np.arange(len(w_ord))[::-1]
    short_names = []
    for _, r in w_ord.iterrows():
        parts = r["dataset_id"].split("_", 2)
        slug = _re.sub(r"_(AA|DNA)_N\d+$", "", parts[2]).replace("_", " ")
        short_names.append(f"{parts[0]}_{parts[1]} {slug} ({r['sequence_alphabet']}, N={r['n_taxa']})")

    # Plot Proposed G_tree bars + Neural Masked RF_norm markers
    colors = [PALETTE[t] for t in w_ord["tier_group"]]
    ax_left.barh(y, w_ord["prop_g_tree"], height=0.72, color=colors, alpha=0.82, edgecolor="#222222", lw=0.4)
    ax_left.scatter(w_ord["neural_rf_masked"], y, color="#111111", s=26, zorder=5, marker="D")
    # Highlight datasets with masked FC > 0 with red star
    fc_mask = w_ord["neural_fc_nodes_masked"] > 0
    ax_left.scatter(
        w_ord.loc[fc_mask, "prop_g_tree"] + 0.025, y[fc_mask],
        color="#D62728", s=70, marker="*", zorder=6,
    )
    # Tier dividers
    ax_left.axhline(len(w_ord) - 5.5, color="#444444", ls="--", lw=0.9)
    ax_left.axhline(len(w_ord) - 25.5, color="#444444", ls="--", lw=0.9)
    ax_left.set_yticks(y)
    ax_left.set_yticklabels(short_names, fontsize=7.5)
    ax_left.set_xlim(0, 1.08)
    ax_left.set_xlabel("Score (G_tree bar | Neural Masked RF_norm diamond)")
    ax_left.set_title("A. All 45 Empirical Datasets: Audit Goodness (G_tree) vs. Neural Error (RF_norm)")
    from matplotlib.lines import Line2D
    legend_handles = [
        mpatches.Patch(color=PALETTE["tier1"], alpha=0.82, label="Tier 1: Wet-Lab G_tree (n=5)"),
        mpatches.Patch(color=PALETTE["tier2"], alpha=0.82, label="Tier 2: Pathogens G_tree (n=20)"),
        mpatches.Patch(color=PALETTE["tier3"], alpha=0.82, label="Tier 3: Phylogenomics G_tree (n=20)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#111111", markersize=6, label="Neural Masked RF_norm"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#D62728", markersize=10, label="Contains Masked FC Error (≥85%)"),
    ]
    ax_left.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.48, -0.065),
        ncol=2, fontsize=8.1, frameon=True,
    )

    # Top-Right: Scalability of CCVR & G_tree vs Taxon Count (N)
    for tier, label in [("tier1", "Tier 1 (Wet-Lab)"), ("tier2", "Tier 2 (Pathogens)"), ("tier3", "Tier 3 (Phylogenomics)")]:
        s = w_ord[w_ord["tier_group"] == tier]
        ax_tr.scatter(s["n_taxa"], s["prop_g_tree"], s=58, c=PALETTE[tier], edgecolor="#222222", lw=0.6, label=label, zorder=4)
    ax_tr.plot([10, 142], [1.0, 1.0], color="#0072B2", ls="-", lw=2.0, label="Proposed CCVR = 1.000 (all 45)")
    ax_tr.scatter(w_ord["n_taxa"], w_ord["b2_g_tree"], s=25, c=PALETTE["Baseline2_Generic_Agent"], marker="x", label="Baseline 2 G_tree (≤0.005)", zorder=3)
    ax_tr.annotate("T3_12 Insects\n(N=138, G=0.92)", xy=(138, 0.920), xytext=(98, 0.68),
                   arrowprops=dict(arrowstyle="->", color="#333333", lw=0.9), fontsize=8.3, fontweight="bold")
    ax_tr.set_xlabel("Alignment Taxon Count (N_taxa)")
    ax_tr.set_ylabel("Score")
    ax_tr.set_ylim(-0.05, 1.08)
    ax_tr.set_xlim(5, 146)
    ax_tr.set_title("B. Taxon-Scale Generalization (N = 13 → 138)")
    ax_tr.legend(loc="lower left", bbox_to_anchor=(0.02, 0.12), fontsize=7.9, frameon=True)

    # Bottom-Right: Tier-Stratified Boxplot of Proposed G_tree & EDR
    tier_m = w_ord.melt(
        id_vars=["dataset_id", "tier_group"],
        value_vars=["prop_g_tree", "prop_bsf", "prop_fgs", "prop_edr"],
        var_name="Metric",
        value_name="Value",
    )
    tier_m["Metric"] = tier_m["Metric"].map({
        "prop_g_tree": "G_tree",
        "prop_bsf": "BSF",
        "prop_fgs": "FGS",
        "prop_edr": "EDR",
    })
    tier_m["tier_group"] = tier_m["tier_group"].map({"tier1": "Tier 1\n(n=5)", "tier2": "Tier 2\n(n=20)", "tier3": "Tier 3\n(n=20)"})
    sns.boxplot(
        data=tier_m, x="Metric", y="Value", hue="tier_group",
        palette=[PALETTE["tier1"], PALETTE["tier2"], PALETTE["tier3"]],
        width=0.65, fliersize=3, ax=ax_br,
    )
    ax_br.axhline(0.90, color="#009E73", ls="--", lw=1.0, alpha=0.8)
    ax_br.set_title("C. Proposed Agent Metrics Stratified by Benchmark Tier")
    ax_br.set_xlabel("")
    ax_br.set_ylabel("Score Distribution")
    ax_br.set_ylim(-0.05, 1.08)
    ax_br.legend(title="", loc="lower left", fontsize=8.2, frameon=True)

    save_fig(fig, "fig4_per_dataset_drilldown_and_scalability")


# ==============================================================================
# FIGURE 5: STATE 4 VERIFICATION GATE RESCUES & HONEST EDR ERROR ANATOMY
# ==============================================================================

def make_fig5_gate_and_edr(wide: pd.DataFrame, node_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4))
    fig.suptitle(
        "Figure 5: Live State 4 Verification Gate Interceptions & Honest Diagnostic Error Anatomy (N = 45)",
        y=1.01,
    )

    # Left panel: The 4 Live State 4 Verification Gate Rescues
    ax = axes[0]
    rescued = node_df[
        (node_df["auditor_method"] == "Proposed_4State_Agent")
        & (node_df["verification_retries"] > 0)
    ].copy()
    labels = []
    pre_vals = []
    post_vals = []
    site_notes = {
        ("T2_11_Dengue_E_AA_N80", "N54"): "Blocked site 171\n(corrected → 174)",
        ("T3_06_PhyloBench_Streptophyta_PF04724_AA_N45", "N20"): "Blocked sites 293, 295\n(Attempt 1/3)",
        ("T3_06_PhyloBench_Streptophyta_PF04724_AA_N45", "N24"): "Blocked site 74\n(Attempt 1/3)",
        ("T3_10_Zhou_StruA5_AnnelidaLBA_AA_N68", "N37"): "Blocked site 178\n(Attempt 1/3)",
    }
    nice_ds = {
        "T2_11_Dengue_E_AA_N80": "T2_11 Dengue E",
        "T3_06_PhyloBench_Streptophyta_PF04724_AA_N45": "T3_06 Streptophyta",
        "T3_10_Zhou_StruA5_AnnelidaLBA_AA_N68": "T3_10 Annelida LBA",
    }
    for _, r in rescued.iterrows():
        lbl = f"{nice_ds.get(r['dataset_id'], r['dataset_id'])}\nNode {r['node_id']}"
        labels.append(lbl)
        pre_vals.append(float(r["pre_gate_ccvr_local"]))
        post_vals.append(float(r["ccvr_local"]))

    y = np.arange(len(labels))[::-1]
    for i, (yi, pre, post) in enumerate(zip(y, pre_vals, post_vals)):
        ax.plot([pre, post], [yi, yi], color="#0072B2", lw=2.8, zorder=2)
        ax.scatter([pre], [yi], color="#D55E00", s=110, zorder=4, label="Pre-Gate Draft (Attempt 0)" if i == 0 else "")
        ax.scatter([post], [yi], color="#009E73", s=120, marker="s", zorder=5, label="Post-Gate Rescued (Attempt 1/3)" if i == 0 else "")
        ax.text(pre - 0.012, yi, f"{pre:.3f}", ha="right", va="center", fontsize=8.8, fontweight="bold", color="#D55E00")
        key = (rescued.iloc[i]["dataset_id"], rescued.iloc[i]["node_id"])
        txt_x = max((pre + post) / 2, 0.945)
        ax.text(txt_x, yi + 0.22, site_notes.get(key, "Rescued"), ha="center", va="bottom", fontsize=8.0, color="#222222")

    ax.axvline(0.90, color="#888888", ls="--", lw=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.0, fontweight="bold")
    ax.set_xlim(0.62, 1.06)
    ax.set_ylim(-0.6, len(labels) - 0.2)
    ax.set_xlabel("Per-Node Coordinate Verification Rate (CCVR_local)")
    ax.set_title("A. Live State 4 Gate Rescues Across 2,199 Audited Nodes (4/4 = 100%)")
    ax.legend(loc="lower left", frameon=True, fontsize=8.5)

    # Right panel: Honest EDR Error Anatomy across all 45 datasets
    ax = axes[1]
    cats = [
        ("Perfect Detection\n(EDR = 1.00)", 30, "#009E73"),
        ("Partial Multi-Stressor\n(EDR = 0.33–0.50)", 8, "#56B4E9"),
        ("Concordant Alarm on\nRF = 0 Trees (EDR = 0)", 3, "#E69F00"),
        ("Blind Recombination\nTrade-off (EDR = 0)", 3, "#CC79A7"),
        ("Local Stressor Shift\n(RSV-A G, EDR = 0)", 1, "#D55E00"),
    ]
    c_labels = [c[0] for c in cats]
    c_counts = [c[1] for c in cats]
    c_colors = [c[2] for c in cats]
    y2 = np.arange(len(cats))[::-1]
    bars = ax.barh(y2, c_counts, color=c_colors, edgecolor="#222222", lw=0.7, alpha=0.90, height=0.62)
    for rect, cnt in zip(bars, c_counts):
        pct = 100.0 * cnt / 45.0
        ax.text(cnt + 0.5, rect.get_y() + rect.get_height() / 2, f"{cnt} / 45 ({pct:.1f}%)",
                va="center", ha="left", fontsize=9.0, fontweight="bold")
    ax.set_yticks(y2)
    ax.set_yticklabels(c_labels, fontsize=8.8)
    ax.set_xlim(0, 38)
    ax.set_xlabel("Number of Empirical Datasets (Total N = 45)")
    ax.set_title("B. Honest EDR Outcome Breakdown (Mean = 0.752; Tier 1 = 0.900)")
    ax.text(
        13.5, 0.35,
        "Zero-leakage audit proof:\n• 30/45 exact hits (66.7%)\n• Suppressing Tool 3 on\n  RF=0 concordant splits\n  alone lifts EDR → 0.819",
        fontsize=8.3, bbox=dict(boxstyle="round,pad=0.35", fc="#FFFDF5", ec="#CCCCCC"),
    )

    fig.tight_layout()
    save_fig(fig, "fig5_verification_gate_and_error_anatomy")


# ==============================================================================
# FIGURE 6: MIRRORED PHYLOGENETIC TREE TANGLEGRAM (T_true vs T_pred) + BIOLOGIST AUDIT
# ==============================================================================

def _layout_cladogram(tree: Tree, leaf_order: list[str] | None = None) -> tuple[dict, dict]:
    """Computes clean rectangular cladogram coordinates (depth_x, y_pos) for ETE3 tree."""
    t = tree.copy()
    if leaf_order is None:
        t.ladderize(direction=1)
        leaves = t.get_leaf_names()
    else:
        leaves = [n.name for n in t.get_leaves()]
    y_pos = {}
    x_pos = {}
    # Assign leaf y from 0..N-1 in traversal order
    for idx, leaf in enumerate(t.get_leaves()):
        y_pos[leaf] = float(idx)
    max_depth = 0
    for node in t.traverse("postorder"):
        if not node.is_leaf():
            y_pos[node] = float(np.mean([y_pos[ch] for ch in node.children]))
    for node in t.traverse("preorder"):
        if node.is_root():
            x_pos[node] = 0.0
        else:
            # Uniform cladogram step so deep topology is crisp & readable
            x_pos[node] = x_pos[node.up] + 1.0
            max_depth = max(max_depth, x_pos[node])
    # Push all leaves to max_depth so tips align flush
    for leaf in t.get_leaves():
        x_pos[leaf] = float(max_depth)
    # Normalize x to [0, 1]
    for node in x_pos:
        x_pos[node] = x_pos[node] / max(max_depth, 1.0)
    return t, x_pos, y_pos


def make_fig6_tree_tanglegram_and_biologist_card() -> None:
    did = "T3_03_PhyloBench_Fungi_PF00022_AA_N45"
    t_true_raw = Tree((DATA_ROOT / "02_ground_truths/tier3" / did / "T_true_rooted.nwk").read_text().strip(), format=1)
    t_pred_raw = Tree((DATA_ROOT / "03_standardized_trees/tier3" / did / "Phyloformer_normalized.nwk").read_text().strip(), format=1)
    prop_rep = json.loads((DATA_ROOT / "04_audit_reports/proposed_agent" / f"{did}_Phyloformer_proposed_qwen_qwen3-14b_report.json").read_text())
    b2_rep = json.loads((DATA_ROOT / "04_audit_reports/baseline2_generic_agent" / f"{did}_Phyloformer_generic_agent_qwen_qwen3-14b_report.json").read_text())
    t11_prop = json.loads((DATA_ROOT / "04_audit_reports/proposed_agent/T3_11_Zhou_ShenA9_Yeast_AA_N96_Phyloformer_proposed_qwen_qwen3-14b_report.json").read_text())
    t11_b2 = json.loads((DATA_ROOT / "04_audit_reports/baseline2_generic_agent/T3_11_Zhou_ShenA9_Yeast_AA_N96_Phyloformer_generic_agent_qwen_qwen3-14b_report.json").read_text())

    # Map clade -> audit status & node info for T_pred
    pred_clade_status: dict[frozenset[str], dict] = {}
    fc_taxa: set[str] = set()
    for na in prop_rep["node_audits"]:
        cl = frozenset(na["predicted_clade_taxa"])
        pred_clade_status[cl] = na
        if na["topological_status"] == "FALSE_CONFIDENCE_ERROR":
            fc_taxa.update(cl)

    true_clades = {frozenset(n.get_leaf_names()) for n in t_true_raw.traverse() if not n.is_leaf() and not n.is_root()}
    pred_clades = set(pred_clade_status.keys())

    t_true, x_t, y_t = _layout_cladogram(t_true_raw)
    t_pred, x_p, y_p = _layout_cladogram(t_pred_raw)

    # Reorder T_pred children heuristically to minimize tangle crossings against T_true
    true_leaf_y = {leaf.name: y_t[leaf] for leaf in t_true.get_leaves()}
    for node in t_pred.traverse("postorder"):
        if not node.is_leaf():
            node.children.sort(key=lambda ch: np.mean([true_leaf_y[lf] for lf in ch.get_leaf_names()]))
    # Recompute y_p after crossing-minimization sort
    for idx, leaf in enumerate(t_pred.get_leaves()):
        y_p[leaf] = float(idx)
    for node in t_pred.traverse("postorder"):
        if not node.is_leaf():
            y_p[node] = float(np.mean([y_p[ch] for ch in node.children]))

    fig = plt.figure(figsize=(15.8, 12.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[2.25, 1.0], hspace=0.14)
    ax = fig.add_subplot(gs[0])
    ax_card = fig.add_subplot(gs[1])
    ax_card.axis("off")

    fig.suptitle(
        "Figure 6: Micro-Level Tree Comparison & Biologist Interpretability Audit — Phyloformer vs. Published Reference",
        y=0.965,
    )

    # Coordinate geometry: Left tree [0.0, 0.36], Tangle gap [0.43, 0.57], Right tree [0.64, 1.0]
    L_SCALE = 0.36
    R_START = 1.00
    R_SCALE = 0.36

    # Draw Left Tree (Published T_true)
    for node in t_true.traverse("preorder"):
        if node.is_root():
            continue
        px, py = x_t[node.up] * L_SCALE, y_t[node.up]
        cx, cy = x_t[node] * L_SCALE, y_t[node]
        cl = frozenset(node.get_leaf_names())
        if node.is_leaf():
            col = "#CC3311" if node.name in fc_taxa else "#333333"
            lw = 1.1 if node.name in fc_taxa else 0.9
        else:
            col = PALETTE["CONCORDANT"] if cl in pred_clades else "#999999"
            lw = 1.5 if cl in pred_clades else 1.2
        ax.plot([px, px, cx], [py, cy, cy], color=col, lw=lw, zorder=2)

    # Draw Right Tree (Phyloformer T_pred, mirrored right-to-left)
    fc_node_xy = None
    for node in t_pred.traverse("preorder"):
        if node.is_root():
            continue
        px, py = R_START - x_p[node.up] * R_SCALE, y_p[node.up]
        cx, cy = R_START - x_p[node] * R_SCALE, y_p[node]
        cl = frozenset(node.get_leaf_names())
        if node.is_leaf():
            col = "#CC3311" if node.name in fc_taxa else "#333333"
            lw = 1.1 if node.name in fc_taxa else 0.9
        else:
            info = pred_clade_status.get(cl)
            st = info["topological_status"] if info else "CONCORDANT"
            col = PALETTE[st]
            lw = 3.0 if st == "FALSE_CONFIDENCE_ERROR" else (2.0 if st == "DISCORDANT_LOW_SUPPORT" else 1.4)
            if st == "FALSE_CONFIDENCE_ERROR":
                fc_node_xy = (cx, cy, info)
        ax.plot([px, px, cx], [py, cy, cy], color=col, lw=lw, zorder=3 if lw >= 2.0 else 2)

    # Highlight the FALSE_CONFIDENCE_ERROR node N34 prominently!
    if fc_node_xy is not None:
        fx, fy, finfo = fc_node_xy
        ax.scatter([fx], [fy], s=140, color=PALETTE["FALSE_CONFIDENCE_ERROR"], edgecolor="black", lw=1.2, zorder=6)
        ax.annotate(
            f"FALSE CONFIDENCE ERROR\nNode {finfo['node_id']} ({finfo['model_support_pct']:.0f}% support!)\n"
            f"16 fungal taxa | LBA ρ = {finfo['diagnosed_failure_mode']['lba_branch_ratio']:.2f}",
            xy=(fx, fy), xytext=(fx + 0.052, fy - 8.0),
            arrowprops=dict(arrowstyle="->", color="#D62728", lw=1.8),
            fontsize=8.6, fontweight="bold", color="#990000",
            bbox=dict(boxstyle="round,pad=0.35", fc="#FFF0F0", ec="#D62728", lw=1.4),
            zorder=7,
        )

    # Tip labels and connecting tangle lines
    pred_leaf_y = {leaf.name: y_p[leaf] for leaf in t_pred.get_leaves()}
    for leaf in t_true.get_leaves():
        nm = leaf.name
        yl = y_t[leaf]
        yr = pred_leaf_y[nm]
        in_fc = nm in fc_taxa
        ax.text(L_SCALE + 0.006, yl, nm, va="center", ha="left", fontsize=6.8,
                fontweight="bold" if in_fc else "normal",
                color="#B00000" if in_fc else "#222222")
        ax.text(R_START - R_SCALE - 0.006, yr, nm, va="center", ha="right", fontsize=6.8,
                fontweight="bold" if in_fc else "normal",
                color="#B00000" if in_fc else "#222222")
        ax.plot([L_SCALE + 0.072, R_START - R_SCALE - 0.072], [yl, yr],
                color="#D62728" if in_fc else "#BBBBBB",
                lw=1.0 if in_fc else 0.55,
                alpha=0.75 if in_fc else 0.55,
                zorder=1)

    ax.text(L_SCALE * 0.5, 45.6, "Published Reference Tree (T_true)\nPhyloBench Fungi PF00022 (N = 45)",
            ha="center", va="bottom", fontsize=10.5, fontweight="bold", color="#222222")
    ax.text(R_START - R_SCALE * 0.5, 45.6, "Phyloformer Predicted Tree (T_pred, B = 100)\nMasked RF = 0.304 | Unmasked RF = 0.674 | 1 Masked FC Error",
            ha="center", va="bottom", fontsize=10.5, fontweight="bold", color="#222222")

    legend_handles = [
        mpatches.Patch(color=PALETTE["CONCORDANT"], label="Concordant Split (Matches Reference)"),
        mpatches.Patch(color="#999999", label="Unmatched Reference Clade (Missed by Phyloformer)"),
        mpatches.Patch(color=PALETTE["DISCORDANT_LOW_SUPPORT"], label="Discordant Low-Support (< 85%, Recognized Uncertainty)"),
        mpatches.Patch(color=PALETTE["FALSE_CONFIDENCE_ERROR"], label="FALSE_CONFIDENCE_ERROR (≥ 85% on Wrong Clade — Red Taxa & Lines)"),
    ]
    ax.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, -0.07), ncol=2, frameon=True, fontsize=8.6)
    ax.set_xlim(-0.02, 1.04)
    ax.set_ylim(-1.2, 47.0)
    ax.axis("off")

    # Bottom Panel: Biologist's Side-by-Side Interpretability Comparison Cards
    left_box = (
        "PROPOSED 4-STATE VERIFICATION-GATED AGENT (Biologist-Ready Audit)\n"
        "──────────────────────────────────────────────────────────────────\n"
        "Case 1 — T3_03 Fungi (Phyloformer, Node N34, 90% Support):\n"
        "  • Verdict: FALSE_CONFIDENCE_ERROR | LBA (ρ_LBA = 113.25)\n"
        "  • Verified Sites (CCVR = 1.00, F1 = 1.00, G_node = 1.00):\n"
        "    M282F (CI=0.80), K290R (CI=1.00), I316L (CI=1.00),\n"
        "    M354L (CI=0.50), S367G (CI=0.50)\n"
        "  • Takeaway: Flags 16-taxon clade as LBA despite 90% support.\n\n"
        "Case 2 — T3_11 ShenA9 Yeast (Phyloformer, Node N6, 98% Support):\n"
        "  • Verdict: FALSE_CONFIDENCE_ERROR | SHORT_BRANCH_HOMOPLASY\n"
        "  • Verified Sites (CCVR = 1.00, G_node = 1.00): S76Q (CI=0.50),\n"
        "    G359R (CI=0.38), S842G (CI=0.56), D881P (CI=0.40) — low-CI\n"
        "    convergent sites driving the 98% overconfident error."
    )
    right_box = (
        "BASELINE 2: GENERIC UNCONSTRAINED AGENT (Same Qwen3-14B, No Gate)\n"
        "──────────────────────────────────────────────────────────────────\n"
        "Case 1 — T3_03 Fungi (Phyloformer, Node N34, 90% Support):\n"
        "  • Confidence Error: Called 90% 'moderate (50–84%)' (BSF = 0)\n"
        "  • Hallucinated Sites (CCVR = 0.00, G_node = 0.00): Cited fake\n"
        "    non-mutations R256R, P259P, A264A, F265F (same AA state!).\n"
        "  • Risk to Biologist: Plausible prose with fabricated evidence.\n\n"
        "Case 2 — T3_11 ShenA9 Yeast (Phyloformer, Node N6, 98% Support):\n"
        "  • CRITICAL FAILURE: Falsely told biologist 'The split is\n"
        "    CONCORDANT with the Reference Tree' on a 98%-supported WRONG\n"
        "    clade and hallucinated coordinates 4, 5, 6, 8!\n"
        "  • Risk to Biologist: Silent false reassurance — worse than\n"
        "    rigorous manual tree & alignment inspection."
    )
    ax_card.text(
        0.005, 0.94, left_box, va="top", ha="left", fontsize=7.8, family="monospace",
        bbox=dict(boxstyle="round,pad=0.50", fc="#EEF7FC", ec="#0072B2", lw=1.5),
        transform=ax_card.transAxes,
    )
    ax_card.text(
        0.512, 0.94, right_box, va="top", ha="left", fontsize=7.8, family="monospace",
        bbox=dict(boxstyle="round,pad=0.50", fc="#FFF5F0", ec="#D55E00", lw=1.5),
        transform=ax_card.transAxes,
    )

    save_fig(fig, "fig6_tree_tanglegram_and_biologist_audit")


# ==============================================================================
# FIGURE 7: PHYLOFORMER TARGET DEEP-DIVE (PROPOSAL SEC. 5.3 & 7.3)
# ==============================================================================

def make_fig7_phyloformer_deep_dive(
    stage_a: pd.DataFrame, node_df: pd.DataFrame, pf_fc_df: pd.DataFrame
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))
    fig.suptitle(
        "Figure 7: Target Deep-Dive — Isolating Phyloformer's Empirical Calibration Failure Regime (N = 26 AA Datasets)",
        y=1.02,
    )

    aa = stage_a[stage_a["sequence_alphabet"] == "AA"].copy()

    # Panel A: Calibration Decoupling (Unmasked RF_norm vs Unmasked FCI_global)
    ax = axes[0]
    for mod, mk, sz, alp in [
        ("Phyloformer", "o", 65, 0.92),
        ("IQ-TREE2", "^", 45, 0.65),
        ("RAxML-NG", "s", 42, 0.60),
    ]:
        s = aa[aa["target_model"] == mod]
        ax.scatter(
            s["rf_norm_unmasked"], s["fci_global_unmasked"] * 100.0,
            color=PALETTE[mod], marker=mk, s=sz, alpha=alp, edgecolor="#222222", lw=0.5, label=mod,
        )
    # Connect paired Phyloformer -> IQ-TREE2 for top FCI datasets
    pf_s = aa[aa["target_model"] == "Phyloformer"].set_index("dataset_id")
    iq_s = aa[aa["target_model"] == "IQ-TREE2"].set_index("dataset_id")
    for did in ["T3_02_PhyloBench_Eukaryota_PF00012_AA_N45", "T3_08_Zhou_NagyA1_FungiLBA_AA_N58", "T3_05_PhyloBench_Metazoa_PF00012_AA_N45"]:
        x0, y0 = iq_s.loc[did, "rf_norm_unmasked"], iq_s.loc[did, "fci_global_unmasked"] * 100.0
        x1, y1 = pf_s.loc[did, "rf_norm_unmasked"], pf_s.loc[did, "fci_global_unmasked"] * 100.0
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color="#CC3311", lw=1.1, alpha=0.7))
    ax.annotate("T3_02 Eukaryota\n(20.9% FCI!)", xy=(0.698, 20.93), xytext=(0.74, 16.5),
                arrowprops=dict(arrowstyle="->", color="#333333", lw=1.0), fontsize=8.2, fontweight="bold")
    ax.annotate("T3_08 NagyA1 LBA\n(7.1% vs 1.8% ML)", xy=(0.393, 7.14), xytext=(0.45, 9.5),
                arrowprops=dict(arrowstyle="->", color="#333333", lw=1.0), fontsize=8.0)
    ax.set_xlim(0.18, 1.03)
    ax.set_xlabel("Unmasked Topological Error (RF_norm)")
    ax.set_ylabel("Unmasked False-Confidence Rate (FCI_global %)")
    ax.set_title("A. Calibration Decoupling vs. ML (n = 26 AA)")
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)

    # Panel B: Stressor Concentration of Phyloformer's 53 Unmasked FC Nodes
    ax = axes[1]
    st_counts = []
    for st in STRESSORS:
        sub_st = aa[aa[f"has_{st}"]]
        pf_n = int(sub_st[sub_st["target_model"] == "Phyloformer"]["false_confidence_nodes_count_unmasked"].sum())
        iq_n = int(sub_st[sub_st["target_model"] == "IQ-TREE2"]["false_confidence_nodes_count_unmasked"].sum())
        rx_n = int(sub_st[sub_st["target_model"] == "RAxML-NG"]["false_confidence_nodes_count_unmasked"].sum())
        st_counts.append((STRESSOR_LABELS[st], pf_n, iq_n, rx_n))
    x = np.arange(len(st_counts))
    w = 0.26
    ax.bar(x - w, [c[1] for c in st_counts], width=w, color=PALETTE["Phyloformer"], edgecolor="#222", lw=0.6, label="Phyloformer")
    ax.bar(x, [c[2] for c in st_counts], width=w, color=PALETTE["IQ-TREE2"], edgecolor="#222", lw=0.6, label="IQ-TREE2")
    ax.bar(x + w, [c[3] for c in st_counts], width=w, color=PALETTE["RAxML-NG"], edgecolor="#222", lw=0.6, label="RAxML-NG")
    for i, c in enumerate(st_counts):
        ax.text(i - w, c[1] + 0.8, str(c[1]), ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#990000")
        ax.text(i, c[2] + 0.8, str(c[2]), ha="center", va="bottom", fontsize=8.0)
        ax.text(i + w, c[3] + 0.8, str(c[3]), ha="center", va="bottom", fontsize=8.0)
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in st_counts], fontsize=8.3)
    ax.set_ylabel("Total Unmasked FC Nodes (≥ 85% Support)")
    ax.set_ylim(0, 52)
    ax.set_title("B. Stressor Attribution of Phyloformer FC Errors\n(45/53 = 85% in LBA Datasets)")
    ax.legend(loc="upper right", frameon=True, fontsize=8.3)

    # Panel C: Node-Level Bootstrap Support vs LBA Branch Ratio on Erroneous Phyloformer Splits
    ax = axes[2]
    pf_nodes = node_df[
        (node_df["auditor_method"] == "Proposed_4State_Agent")
        & (node_df["target_model"] == "Phyloformer")
        & (node_df["in_true_unmasked"] == False)
    ].copy()
    pf_nodes["lba_clipped"] = np.clip(pf_nodes["lba_branch_ratio"], 0.1, 300.0)
    is_fc = pf_nodes["model_support_pct"] >= 85.0
    is_mfc = pf_nodes["topological_status"] == "FALSE_CONFIDENCE_ERROR"

    ax.scatter(
        pf_nodes.loc[~is_fc, "lba_clipped"], pf_nodes.loc[~is_fc, "model_support_pct"],
        s=14, alpha=0.28, color="#777777", label=f"Erroneous <85% (n={(~is_fc).sum()})",
    )
    ax.scatter(
        pf_nodes.loc[is_fc & (~is_mfc), "lba_clipped"], pf_nodes.loc[is_fc & (~is_mfc), "model_support_pct"],
        s=42, alpha=0.85, color="#EE7733", edgecolor="#222222", lw=0.5,
        label=f"Unmasked FC ≥85% (n={(is_fc & ~is_mfc).sum()})",
    )
    ax.scatter(
        pf_nodes.loc[is_mfc, "lba_clipped"], pf_nodes.loc[is_mfc, "model_support_pct"],
        s=120, marker="*", color="#D62728", edgecolor="#111111", lw=0.7, zorder=6,
        label=f"Masked FC ≥85% (n={is_mfc.sum()})",
    )
    ax.annotate("T3_03 N34\n(ρ=113.3, 90%)", xy=(113.25, 90.0), xytext=(14.0, 68.0),
                arrowprops=dict(arrowstyle="->", color="#990000", lw=1.0), fontsize=7.8, fontweight="bold", color="#990000")
    ax.axhline(85.0, color="#D62728", ls="--", lw=1.3, label="False-Confidence Threshold (τ=85%)")
    ax.axvline(5.0, color="#0072B2", ls=":", lw=1.2, label="LBA Regime Threshold (ρ_LBA=5)")
    ax.set_xscale("log")
    ax.set_xlabel("Clade LBA Branch-Length Ratio (ρ_LBA, log scale)")
    ax.set_ylabel("Phyloformer Bootstrap Support (%)")
    ax.set_ylim(-3, 106)
    ax.set_title(f"C. Phyloformer Erroneous Splits (n = {len(pf_nodes)} Nodes):\nSupport vs. Clade LBA Ratio")
    ax.legend(loc="lower right", bbox_to_anchor=(0.99, 0.03), fontsize=7.3, frameon=True, framealpha=0.94)

    fig.tight_layout()
    save_fig(fig, "fig7_phyloformer_deep_dive")


# ==============================================================================
# LATEX TABLES GENERATOR (COPY-PASTE BOOKTABS)
# ==============================================================================

def write_latex_tables(stage_a: pd.DataFrame, stage_b: pd.DataFrame) -> None:
    sa_stats = json.loads((STAT_DIR / "stage_a_statistical_suite.json").read_text())
    sb_stats = json.loads((STAT_DIR / "replicate_level_statistical_suite.json").read_text())

    lines = [
        "% Auto-generated booktabs LaTeX tables from N = 45 Empirical Corpus",
        "% Requires: \\usepackage{booktabs}",
        "",
        "% === TABLE 1: STAGE A AGGREGATE PERFORMANCE ===",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Stage A Empirical Benchmark: Deep-Learning vs. Classical ML Models ($N=45$, $B=100$ Bootstraps).}",
        "\\label{tab:stage_a_summary}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llcccccc}",
        "\\toprule",
        "Molecule ($n$) & Model & Masked $\\text{RF}_{\\text{norm}}$ & Masked FC & Unmasked $\\text{RF}_{\\text{norm}}$ & Unmasked $\\text{FCI}_{\\text{global}}$ & Unmasked $\\text{FCI}_{\\text{cond}}$ & Unmasked FC \\\\",
        "\\midrule",
    ]
    for alpha, label, order in [
        ("AA", "Protein / AA ($n=26$)", ["Phyloformer", "IQ-TREE2", "RAxML-NG", "FastTree2"]),
        ("DNA", "DNA ($n=19$)", ["Fusang", "IQ-TREE2", "RAxML-NG", "FastTree2"]),
    ]:
        sub = stage_a[stage_a["sequence_alphabet"] == alpha]
        for idx, mod in enumerate(order):
            s = sub[sub["target_model"] == mod]
            mol_col = label if idx == 0 else ""
            bold = mod in ("Phyloformer", "Fusang")
            fmt = (lambda v: f"\\textbf{{{v}}}") if bold else (lambda v: v)
            lines.append(
                f"{mol_col} & {fmt(mod)} & {fmt(f'{s.rf_norm.mean():.4f}')} & "
                f"{fmt(str(int(s.false_confidence_nodes_count.sum())))} & "
                f"{fmt(f'{s.rf_norm_unmasked.mean():.4f}')} & "
                f"{fmt(f'{s.fci_global_unmasked.mean():.4f}')} & "
                f"{fmt(f'{s.fci_conditional_unmasked.mean():.4f}')} & "
                f"{fmt(str(int(s.false_confidence_nodes_count_unmasked.sum())))} \\\\"
            )
        if alpha == "AA":
            lines.append("\\midrule")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
        "",
        "% === TABLE 2: STAGE B AUDITOR ABLATION ===",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Stage B Faithfulness \\& Grounding Ablation on Identical \\texttt{Qwen3-14B} ($N=45$, $K=2{,}199$ Internal Nodes).}",
        "\\label{tab:stage_b_summary}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lccccccccc}",
        "\\toprule",
        "Auditor Method & $\\text{CCVR}$ & $\\text{BSF}$ & $\\text{LCR}$ & $F_1$ & $\\text{IG}$ & $\\text{FGS}$ & $\\text{EDR}$ & $G_{\\text{node}}$ & $G_{\\text{tree}}$ \\\\",
        "\\midrule",
    ])
    for m_key, m_disp in [
        ("Proposed_4State_Agent", "\\textbf{Proposed 4-State Agent}"),
        ("Baseline1_ZeroShot_LLM", "Baseline 1 (Zero-Shot LLM)"),
        ("Baseline2_Generic_Agent", "Baseline 2 (Generic Agent)"),
    ]:
        s = stage_b[stage_b["auditor_method"] == m_key]
        lines.append(
            f"{m_disp} & {s.ccvr.mean():.4f} & {s.bsf.mean():.4f} & {s.lcr.mean():.4f} & "
            f"{s.mean_feature_f1.mean():.4f} & {s.mean_ig.mean():.4f} & {s.mean_fgs.mean():.4f} & "
            f"{s.edr.mean():.4f} & {s.mean_g_node.mean():.4f} & {s.g_tree.mean():.4f} \\\\"
        )
    b1p = sb_stats["vs_baseline1_zeroshot_across_replicates"]
    b2p = sb_stats["vs_baseline2_generic_across_replicates"]
    lines.extend([
        "\\midrule",
        f"$p_{{\\text{{FDR}}}}$ vs. Baseline 1 & $<10^{{-12}}$ & $<10^{{-12}}$* & {b1p['wilcoxon_lcr']['p_fdr_bh']:.4f}$^\\dagger$ & $<10^{{-12}}$ & $<10^{{-12}}$ & $<10^{{-12}}$ & {b1p['wilcoxon_edr']['p_fdr_bh']:.4f} & $<10^{{-12}}$ & $<10^{{-12}}$ \\\\",
        f"$p_{{\\text{{FDR}}}}$ vs. Baseline 2 & $<10^{{-12}}$ & {b2p['mcnemar_bsf_pooled_nodes']['p_fdr_bh']:.4f}$^\\dagger$ & {b2p['wilcoxon_lcr']['p_fdr_bh']:.4f} & $<10^{{-12}}$ & $<10^{{-12}}$ & $<10^{{-12}}$ & {b2p['wilcoxon_edr']['p_fdr_bh']:.4f} & $<10^{{-12}}$ & $<10^{{-12}}$ \\\\",
        "\\bottomrule",
        "\\end{tabular}}",
        "\\vspace{3pt}\\\\\\footnotesize *Pooled node-level McNemar test ($K=2{,}199$). $^\\dagger$Baseline marginally higher by $\\approx 1.3\\%$ (LCR vs. B1 due to concordant-node Tool~3 alerts; pooled BSF vs. B2 due to schema-label lexical priming).",
        "\\end{table}",
    ])
    (OUT_DIR / "tables_latex.tex").write_text("\n".join(lines) + "\n")
    print(f"[+] Saved tables_latex.tex")


def main() -> None:
    setup_pub_style()
    stage_a, stage_b, wide, node_df, pf_fc_df = build_tidy_tables()
    make_fig1_stageA_overview(stage_a)
    make_fig2_stressor_heatmap(stage_a)
    make_fig3_stageB_hero(stage_b)
    make_fig4_drilldown_scalability(wide)
    make_fig5_gate_and_edr(wide, node_df)
    make_fig6_tree_tanglegram_and_biologist_card()
    make_fig7_phyloformer_deep_dive(stage_a, node_df, pf_fc_df)
    write_latex_tables(stage_a, stage_b)
    print(f"\n[DONE] All tidy CSVs, 7 publication figures (PNG+PDF), and LaTeX tables written to {OUT_DIR}")


if __name__ == "__main__":
    main()
