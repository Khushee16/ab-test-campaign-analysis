"""
A/B Test — Email Campaign Experiment Analysis
===============================================
Simulates and statistically analyzes a two-variant email campaign
on 20,000 users to determine whether observed CTR improvements
are statistically significant or due to chance.

Author: Khushi Khatri
Stack : Python, SciPy, Pandas, Matplotlib
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from scipy.stats import chi2_contingency, ttest_ind, norm
import os, warnings
warnings.filterwarnings("ignore")

np.random.seed(42)
os.makedirs("outputs", exist_ok=True)


# ── 1. Experiment Setup ───────────────────────────────────────────────────────
EXPERIMENT_CONFIG = {
    "name"          : "Q4 Email Campaign — Subject Line Optimisation",
    "control_name"  : "Variant A — Original subject line",
    "treatment_name": "Variant B — Personalised subject line",
    "n_control"     : 10_000,
    "n_treatment"   : 10_000,
    "alpha"         : 0.05,     # significance level
    "power"         : 0.80,     # desired statistical power
}

# True population rates (hidden — simulates ground truth)
TRUE_CONTROL_CTR   = 0.082
TRUE_TREATMENT_CTR = 0.094   # ~14.6% relative lift


# ── 2. Data Generation ────────────────────────────────────────────────────────
def generate_experiment_data():
    n_ctrl = EXPERIMENT_CONFIG["n_control"]
    n_trt  = EXPERIMENT_CONFIG["n_treatment"]

    segments = ["New Users","Returning","Premium","Inactive"]

    control_df = pd.DataFrame({
        "user_id"  : np.arange(1, n_ctrl + 1),
        "variant"  : "A",
        "segment"  : np.random.choice(segments, n_ctrl, p=[.25,.40,.20,.15]),
        "opened"   : np.random.binomial(1, 0.38, n_ctrl),
        "clicked"  : np.random.binomial(1, TRUE_CONTROL_CTR, n_ctrl),
        "converted": np.random.binomial(1, 0.031, n_ctrl),
        "time_spent": np.random.exponential(45, n_ctrl).round(1),
    })

    treatment_df = pd.DataFrame({
        "user_id"  : np.arange(n_ctrl + 1, n_ctrl + n_trt + 1),
        "variant"  : "B",
        "segment"  : np.random.choice(segments, n_trt, p=[.25,.40,.20,.15]),
        "opened"   : np.random.binomial(1, 0.44, n_trt),
        "clicked"  : np.random.binomial(1, TRUE_TREATMENT_CTR, n_trt),
        "converted": np.random.binomial(1, 0.038, n_trt),
        "time_spent": np.random.exponential(52, n_trt).round(1),
    })

    df = pd.concat([control_df, treatment_df], ignore_index=True)
    return df, control_df, treatment_df


# ── 3. Statistical Tests ──────────────────────────────────────────────────────
def run_statistical_tests(control_df, treatment_df):
    print("=" * 62)
    print(f"  EXPERIMENT: {EXPERIMENT_CONFIG['name']}")
    print("=" * 62)

    results = {}

    # ── A. Chi-square test on CTR ─────────────────────────────────
    ctrl_click  = control_df["clicked"].sum()
    ctrl_no     = len(control_df) - ctrl_click
    trt_click   = treatment_df["clicked"].sum()
    trt_no      = len(treatment_df) - trt_click

    contingency = np.array([[ctrl_click, ctrl_no],[trt_click, trt_no]])
    chi2, p_chi2, dof, expected = chi2_contingency(contingency)

    ctrl_ctr = ctrl_click / len(control_df)
    trt_ctr  = trt_click  / len(treatment_df)
    rel_lift = (trt_ctr - ctrl_ctr) / ctrl_ctr * 100

    print(f"\n📊 CLICK-THROUGH RATE (CTR) — Chi-Square Test")
    print(f"  Control   CTR : {ctrl_ctr*100:.2f}%  ({ctrl_click:,} / {len(control_df):,})")
    print(f"  Treatment CTR : {trt_ctr*100:.2f}%  ({trt_click:,} / {len(treatment_df):,})")
    print(f"  Absolute lift : +{(trt_ctr - ctrl_ctr)*100:.2f} pp")
    print(f"  Relative lift : +{rel_lift:.1f}%")
    print(f"  Chi² statistic: {chi2:.4f}")
    print(f"  p-value       : {p_chi2:.6f}")
    print(f"  Significant   : {'✅ YES' if p_chi2 < EXPERIMENT_CONFIG['alpha'] else '❌ NO'} (α={EXPERIMENT_CONFIG['alpha']})")

    results["ctr"] = {"chi2": chi2, "p": p_chi2, "ctrl": ctrl_ctr, "trt": trt_ctr, "lift": rel_lift}

    # ── B. Two-sample t-test on time spent ───────────────────────
    t_stat, p_ttest = ttest_ind(control_df["time_spent"], treatment_df["time_spent"])

    print(f"\n⏱  TIME SPENT ON SITE — Two-Sample t-Test")
    print(f"  Control   mean : {control_df['time_spent'].mean():.1f}s")
    print(f"  Treatment mean : {treatment_df['time_spent'].mean():.1f}s")
    print(f"  t-statistic   : {t_stat:.4f}")
    print(f"  p-value       : {p_ttest:.6f}")
    print(f"  Significant   : {'✅ YES' if p_ttest < EXPERIMENT_CONFIG['alpha'] else '❌ NO'}")

    results["time"] = {"t": t_stat, "p": p_ttest}

    # ── C. Conversion rate ────────────────────────────────────────
    ctrl_conv = control_df["converted"].mean()
    trt_conv  = treatment_df["converted"].mean()
    conv_z    = (trt_conv - ctrl_conv) / np.sqrt(
                    ctrl_conv*(1-ctrl_conv)/len(control_df) +
                    trt_conv*(1-trt_conv)/len(treatment_df))
    p_conv = 2 * (1 - norm.cdf(abs(conv_z)))

    print(f"\n💳 CONVERSION RATE — Z-Test")
    print(f"  Control   CVR : {ctrl_conv*100:.2f}%")
    print(f"  Treatment CVR : {trt_conv*100:.2f}%")
    print(f"  z-statistic   : {conv_z:.4f}")
    print(f"  p-value       : {p_conv:.6f}")
    print(f"  Significant   : {'✅ YES' if p_conv < EXPERIMENT_CONFIG['alpha'] else '❌ NO'}")

    results["conv"] = {"z": conv_z, "p": p_conv, "ctrl": ctrl_conv, "trt": trt_conv}

    # ── D. Confidence interval for CTR lift ───────────────────────
    se   = np.sqrt(ctrl_ctr*(1-ctrl_ctr)/len(control_df) +
                   trt_ctr*(1-trt_ctr)/len(treatment_df))
    diff = trt_ctr - ctrl_ctr
    ci_lo, ci_hi = diff - 1.96*se, diff + 1.96*se

    print(f"\n📐 95% Confidence Interval for CTR lift")
    print(f"  [{ci_lo*100:+.2f} pp,  {ci_hi*100:+.2f} pp]")
    if ci_lo > 0:
        print("  ✅ Entire CI above zero → reject H₀ confidently")

    results["ci"] = (ci_lo, ci_hi, diff)

    # ── E. Recommendation ────────────────────────────────────────
    print("\n" + "=" * 62)
    if p_chi2 < EXPERIMENT_CONFIG["alpha"] and ci_lo > 0:
        print("  RECOMMENDATION: Roll out Variant B to 100% of users.")
        print(f"  Expected CTR improvement: +{rel_lift:.1f}%")
    else:
        print("  RECOMMENDATION: No significant improvement detected.")
        print("  Continue with Variant A or run a new experiment.")
    print("=" * 62)

    return results


# ── 4. Segment Analysis ───────────────────────────────────────────────────────
def segment_analysis(df):
    print("\nSEGMENT-LEVEL CTR BREAKDOWN")
    print("-" * 50)
    seg = df.groupby(["segment","variant"])["clicked"].mean().unstack() * 100
    seg.columns = ["CTR_A (%)","CTR_B (%)"]
    seg["Lift (pp)"] = (seg["CTR_B (%)"] - seg["CTR_A (%)"]).round(2)
    print(seg.round(2).to_string())
    seg.to_csv("outputs/segment_analysis.csv")
    return seg


# ── 5. Visualisations ─────────────────────────────────────────────────────────
def plot_results(control_df, treatment_df, results, seg_df):
    fig = plt.figure(figsize=(18, 12))
    fig.suptitle("A/B Test Results — Email Campaign Experiment", fontsize=15, fontweight="bold")
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    ctrl_ctr = results["ctr"]["ctrl"]
    trt_ctr  = results["ctr"]["trt"]
    ci_lo, ci_hi, diff = results["ci"]

    # 1 CTR bar comparison
    ax1 = fig.add_subplot(gs[0, 0])
    bars = ax1.bar(["Variant A\n(Control)","Variant B\n(Treatment)"],
                   [ctrl_ctr*100, trt_ctr*100],
                   color=["#aaaaaa","#1a5fa8"], width=0.5)
    ax1.set_title("Click-Through Rate (%)")
    ax1.set_ylabel("CTR (%)")
    for bar, val in zip(bars, [ctrl_ctr*100, trt_ctr*100]):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                 f"{val:.2f}%", ha="center", fontsize=10, fontweight="bold")
    p_val = results["ctr"]["p"]
    ax1.set_title(f"CTR Comparison\np={p_val:.4f} {'✓ Significant' if p_val<0.05 else '✗ Not significant'}")

    # 2 Conversion rate comparison
    ax2 = fig.add_subplot(gs[0, 1])
    ctrl_cv = results["conv"]["ctrl"]
    trt_cv  = results["conv"]["trt"]
    bars = ax2.bar(["Variant A","Variant B"], [ctrl_cv*100, trt_cv*100],
                   color=["#aaaaaa","#1D9E75"], width=0.5)
    ax2.set_title("Conversion Rate (%)")
    ax2.set_ylabel("CVR (%)")
    for bar, val in zip(bars, [ctrl_cv*100, trt_cv*100]):
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02,
                 f"{val:.2f}%", ha="center", fontsize=10, fontweight="bold")

    # 3 95% CI plot
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.barh([0], [diff*100], xerr=[(diff-ci_lo)*100], capsize=8,
             color="#1a5fa8" if ci_lo > 0 else "#e05c2a", height=0.4)
    ax3.axvline(0, color="black", linestyle="--", linewidth=1.2)
    ax3.set_yticks([])
    ax3.set_xlabel("CTR Lift (pp)")
    ax3.set_title(f"95% CI for CTR Lift\n[{ci_lo*100:+.2f}, {ci_hi*100:+.2f} pp]")
    ax3.text(diff*100, 0, f" {diff*100:+.2f}pp", va="center", fontsize=10, fontweight="bold")

    # 4 Time spent distribution
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.hist(control_df["time_spent"],   bins=50, alpha=0.6, label="Variant A", color="#aaaaaa")
    ax4.hist(treatment_df["time_spent"], bins=50, alpha=0.6, label="Variant B", color="#1a5fa8")
    ax4.set_title("Time Spent Distribution (seconds)")
    ax4.set_xlabel("Time (s)")
    ax4.legend()

    # 5 Segment CTR lift
    ax5 = fig.add_subplot(gs[1, 1])
    colors = ["#1D9E75" if v > 0 else "#E24B4A" for v in seg_df["Lift (pp)"]]
    ax5.barh(seg_df.index, seg_df["Lift (pp)"], color=colors)
    ax5.axvline(0, color="black", linestyle="--", linewidth=1)
    ax5.set_title("CTR Lift by Segment (pp)")
    ax5.set_xlabel("Lift (percentage points)")

    # 6 Funnel chart
    ax6 = fig.add_subplot(gs[1, 2])
    funnel_labels = ["Sent","Opened","Clicked","Converted"]
    ctrl_funnel  = [len(control_df),
                    control_df["opened"].sum(),
                    control_df["clicked"].sum(),
                    control_df["converted"].sum()]
    trt_funnel   = [len(treatment_df),
                    treatment_df["opened"].sum(),
                    treatment_df["clicked"].sum(),
                    treatment_df["converted"].sum()]
    x = np.arange(len(funnel_labels))
    ax6.bar(x - 0.2, ctrl_funnel, 0.35, label="Variant A", color="#aaaaaa")
    ax6.bar(x + 0.2, trt_funnel,  0.35, label="Variant B", color="#1a5fa8")
    ax6.set_xticks(x); ax6.set_xticklabels(funnel_labels)
    ax6.set_title("Conversion Funnel: A vs B")
    ax6.set_ylabel("Users")
    ax6.legend()

    plt.savefig("outputs/ab_test_results.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("\n✅ Results chart saved → outputs/ab_test_results.png")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("🚀 A/B Test Analysis Pipeline\n")

    df, control_df, treatment_df = generate_experiment_data()
    print(f"Total users   : {len(df):,}  (Control: {len(control_df):,} | Treatment: {len(treatment_df):,})\n")

    results = run_statistical_tests(control_df, treatment_df)
    seg_df  = segment_analysis(df)
    plot_results(control_df, treatment_df, results, seg_df)

    # Save summary
    summary = {
        "metric"      : ["CTR (Chi-Square)","Time Spent (t-test)","CVR (Z-test)"],
        "statistic"   : [results["ctr"]["chi2"], results["time"]["t"], results["conv"]["z"]],
        "p_value"     : [results["ctr"]["p"],    results["time"]["p"], results["conv"]["p"]],
        "significant" : [p < 0.05 for p in [results["ctr"]["p"], results["time"]["p"], results["conv"]["p"]]],
    }
    pd.DataFrame(summary).to_csv("outputs/test_summary.csv", index=False)
    print("✅ Test summary saved → outputs/test_summary.csv")
    print("\n✅ All done!")
