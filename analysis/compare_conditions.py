"""
Cross-condition comparison for the BIOE70077 coursework.

Takes the per-condition outputs written by analysis/make_figures.py and produces
the figures and tables used in the paper:

  fig_learning_curves.png      all conditions overlaid, mean +/- sd across seeds
  fig_variance.png             per-seed time in range, showing between-seed spread
  fig_planning_activation.png  glucose-prediction RMSE vs training, with the
                               threshold that gates the planning phase
  table_main_results.csv       every condition plus the clinical baselines
  table_statistics.csv         Mann-Whitney U with Pearson r, as used in the paper

Metrics are not recomputed here: they come from the per-episode files written by
make_figures.py, which uses the authors' own visualiser.statistics functions.

Usage, from the repository root with the g2p2c environment active:

    python analysis/compare_conditions.py

Optional: restrict or reorder the conditions, and name the clinical folders:

    python analysis/compare_conditions.py --labels PPO G2P2C_NOPLAN G2P2C \
        --clinical BBI:clinical_bbi_adol0/real.csv BBHE:clinical_bbhe_adol0/linear.csv
"""

import argparse
import glob
import itertools
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
OUT_DIR = os.path.join(REPO_ROOT, "results_summary")

# Display names and plotting colours, keyed by the --label passed to make_figures.py.
STYLE = {
    "PPO": ("PPO", "#2b6cb0"),
    "G2P2C_NOPLAN": ("G2P2C, planning ablated", "#d69e2e"),
    "G2P2C": ("G2P2C (full)", "#2f855a"),
}

RMSE_THRESHOLD = 15.0   # agents/g2p2c/g2p2c.py: planning runs only below this
TEST_EVERY = 5          # evaluation frequency used in this reproduction
STEPS_PER_ROLLOUT = 16 * 256
EPISODE_STEPS = 288     # a full simulated day


def display_name(label):
    return STYLE.get(label.upper(), (label, "#718096"))[0]


def colour(label):
    return STYLE.get(label.upper(), (label, "#718096"))[1]


def load_condition(label):
    """Per-seed means and per-episode records for one condition."""
    stem = label.lower()
    per_seed = pd.read_csv(os.path.join(OUT_DIR, "per_seed_%s.csv" % stem))
    episodes = pd.read_csv(os.path.join(OUT_DIR, "validation_episodes_%s.csv" % stem))
    return per_seed, episodes


def learning_curve(run, metric="normo"):
    """Mean across testing workers at each evaluation round, for one run."""
    pattern = os.path.join(RESULTS_DIR, run, "testing", "data",
                           "testing_episode_summary_5*.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(
            "No evaluation logs for run '%s'. Expected files matching %s. "
            "The raw results/ folders are needed for the figures, not just "
            "results_summary/." % (run, pattern))
    series = [pd.read_csv(f)[metric].values for f in files]
    n = min(len(s) for s in series)
    return np.array([s[:n] for s in series]).mean(axis=0)


def plot_learning_curves(labels):
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    lo, hi = np.inf, -np.inf
    for label in labels:
        per_seed, _ = load_condition(label)
        curves = [learning_curve(r) for r in per_seed["run"]]
        n = min(len(c) for c in curves)
        arr = np.array([c[:n] for c in curves])
        steps = np.arange(n) * TEST_EVERY * STEPS_PER_ROLLOUT / 1000.0
        mean, sd = arr.mean(axis=0), arr.std(axis=0, ddof=1)
        ax.plot(steps, mean, color=colour(label), lw=2.0, label=display_name(label))
        ax.fill_between(steps, mean - sd, mean + sd, color=colour(label), alpha=0.15)
        lo = min(lo, (mean - sd).min())
        hi = max(hi, (mean + sd).max())
    ax.set_xlabel("Environment steps (thousands)")
    ax.set_ylabel("Time in range 70-180 mg/dL (%)")
    ax.set_title("Training progress, adolescent#001 (mean $\\pm$ sd over 3 seeds)")
    # Zoom to the data: a fixed 0-100 axis leaves most of the panel empty.
    ax.set_ylim(max(0, lo - 3), min(100, hi + 3))
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "fig_learning_curves.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path

def plot_variance(labels):
    """Per-seed final time in range, which is where the variance claim lives."""
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    for i, label in enumerate(labels):
        per_seed, _ = load_condition(label)
        values = per_seed["normo"].values
        jitter = np.linspace(-0.08, 0.08, len(values))
        ax.scatter(np.full(len(values), i) + jitter, values,
                   color=colour(label), s=55, zorder=3, label=display_name(label))
        ax.errorbar(i, values.mean(), yerr=values.std(ddof=1), color="black",
                    capsize=6, lw=1.4, zorder=2)
        ax.annotate("sd = %.1f" % values.std(ddof=1),
                    (i, min(values.min(), values.mean() - values.std(ddof=1)) - 1.5),
                    ha="center", fontsize=9)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([display_name(l) for l in labels], fontsize=9)
    ax.set_ylabel("Time in range 70-180 mg/dL (%)")
    ax.set_ylim(73, 98)
    ax.set_title("Between-seed variability of the final policy")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "fig_variance.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path

def plot_planning_activation(label="G2P2C"):
    """Glucose-prediction accuracy over training, and when planning switched on.

    The planning phase is gated in agents/g2p2c/g2p2c.py on the mean prediction
    RMSE of the training workers falling below 15 mg/dL. That quantity is printed
    but not saved, so the curve below uses aBGP_rmse recorded for the evaluation
    workers, which tracks the same model. Planning-active updates are read from
    planning_model_log.csv, which is written by the implementation itself.
    """
    per_seed, _ = load_condition(label)
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    shades = ["#1a4f8a", "#c05621", "#2f855a"]
    dashes = ["-", "--", "-."]

    for i, run in enumerate(per_seed["run"]):
        files = sorted(glob.glob(os.path.join(
            RESULTS_DIR, run, "testing", "data", "testing_episode_summary_5*.csv")))
        series = [pd.read_csv(f)["aBGP_rmse"].values for f in files]
        n = min(len(s) for s in series)
        rmse = np.array([s[:n] for s in series]).mean(axis=0)
        rollouts = np.arange(n) * TEST_EVERY
        ax.plot(rollouts, rmse, color=shades[i % len(shades)],
                ls=dashes[i % len(dashes)], lw=1.8, label="seed %d" % (i + 1))

        plan = pd.read_csv(os.path.join(RESULTS_DIR, run, "planning_model_log.csv"))
        active = plan.index[(plan["plan_grad"] != 0) | (plan["plan_loss"] != 0)]
        if len(active):
            ax.axvline(active.min(), color=shades[i % len(shades)], ls=":", lw=1.4,
                       alpha=0.8)
            ax.annotate("planning on\n(seed %d, rollout %d)" % (i + 1, active.min()),
                        (active.min(), 150 - 35 * i), fontsize=8, rotation=0,
                        ha="right", va="center", color=shades[i % len(shades)])

    ax.axhline(RMSE_THRESHOLD, color="#c53030", ls="--", lw=1.4,
               label="planning threshold (15 mg/dL)")
    ax.set_xlabel("Rollout (policy update)")
    ax.set_ylabel("Glucose-prediction RMSE (mg/dL)")
    ax.set_title("When the planning phase becomes active")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "fig_planning_activation.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def planning_activity(labels):
    """How many policy updates actually ran the planning phase, per run."""
    rows = []
    for label in labels:
        per_seed, _ = load_condition(label)
        for run in per_seed["run"]:
            path = os.path.join(RESULTS_DIR, run, "planning_model_log.csv")
            if not os.path.exists(path):
                continue
            plan = pd.read_csv(path)
            active = plan.index[(plan["plan_grad"] != 0) | (plan["plan_loss"] != 0)]
            rows.append(dict(condition=display_name(label), run=run,
                             updates=len(plan), planning_updates=len(active),
                             first_planning_update=int(active.min()) if len(active) else None))
    return pd.DataFrame(rows)


def clinical_row(name, relative_path):
    path = os.path.join(RESULTS_DIR, *relative_path.split("/"))
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path)
    return dict(condition=name, seeds=np.nan, episodes=len(d),
                tir_mean=d["normo"].mean(), tir_sd=np.nan,
                hypo=d["hypo"].mean(), sev_hypo=d["sev_hypo"].mean(),
                hyper=d["hyper"].mean(), sev_hyper=d["sev_hyper"].mean(),
                ri=d["ri"].mean(), reward_mean=np.nan, reward_sd=np.nan,
                failures=int((d["survival"] < EPISODE_STEPS).sum()),
                failure_rate=100.0 * (d["survival"] < EPISODE_STEPS).mean())


def main_table(labels, clinical):
    rows = []
    for label in labels:
        per_seed, episodes = load_condition(label)
        rows.append(dict(
            condition=display_name(label),
            seeds=len(per_seed),
            episodes=len(episodes),
            tir_mean=per_seed["normo"].mean(),
            tir_sd=per_seed["normo"].std(ddof=1),
            hypo=per_seed["hypo"].mean(),
            sev_hypo=per_seed["sev_hypo"].mean(),
            hyper=per_seed["hyper"].mean(),
            sev_hyper=per_seed["sev_hyper"].mean(),
            ri=per_seed["ri"].mean(),
            reward_mean=per_seed["reward"].mean(),
            reward_sd=per_seed["reward"].std(ddof=1),
            failures=int((episodes["steps"] < EPISODE_STEPS).sum()),
            failure_rate=100.0 * (episodes["steps"] < EPISODE_STEPS).mean(),
        ))
    for name, rel in clinical:
        row = clinical_row(name, rel)
        if row is not None:
            rows.append(row)
    return pd.DataFrame(rows)


def statistics_table(labels, metrics=("reward", "normo")):
    """Mann-Whitney U with Pearson r, following the original paper's analysis.

    Note: this pools validation episodes across seeds and treats them as
    independent, as the original paper does. Episodes from the same trained
    policy are not independent, so these p-values should be read alongside the
    per-seed values in table_main_results.csv.
    """
    rows = []
    for a, b in itertools.combinations(labels, 2):
        _, ea = load_condition(a)
        _, eb = load_condition(b)
        for metric in metrics:
            x, y = ea[metric].dropna(), eb[metric].dropna()
            u, p = mannwhitneyu(x, y, alternative="two-sided")
            n = len(x) + len(y)
            z = (u - len(x) * len(y) / 2.0) / np.sqrt(len(x) * len(y) * (n + 1) / 12.0)
            rows.append(dict(metric=metric,
                             condition_a=display_name(a), condition_b=display_name(b),
                             mean_a=x.mean(), mean_b=y.mean(),
                             median_a=x.median(), median_b=y.median(),
                             n_a=len(x), n_b=len(y),
                             U=u, p_value=p, effect_size_r=abs(z) / np.sqrt(n)))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", nargs="+",
                        default=["PPO", "G2P2C_NOPLAN", "G2P2C"],
                        help="Condition labels, in the order they should appear.")
    parser.add_argument("--clinical", nargs="*",
                        default=["BBI:clinical_bbi_adol0/real.csv",
                                 "BBHE:clinical_bbhe_adol0/linear.csv"],
                        help="Clinical baselines as NAME:path-relative-to-results.")
    parser.add_argument("--planning-label", default="G2P2C",
                        help="Condition to use for the planning-activation figure.")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    clinical = [c.split(":", 1) for c in args.clinical]

    table = main_table(args.labels, clinical)
    table_path = os.path.join(OUT_DIR, "table_main_results.csv")
    table.to_csv(table_path, index=False)

    stats = statistics_table(args.labels)
    stats_path = os.path.join(OUT_DIR, "table_statistics.csv")
    stats.to_csv(stats_path, index=False)

    activity = planning_activity(args.labels)
    activity_path = os.path.join(OUT_DIR, "table_planning_activity.csv")
    activity.to_csv(activity_path, index=False)

    written = [table_path, stats_path, activity_path]
    for name, make in (("learning-curve", lambda: plot_learning_curves(args.labels)),
                       ("variance", lambda: plot_variance(args.labels)),
                       ("planning-activation",
                        lambda: plot_planning_activation(args.planning_label))):
        try:
            written.append(make())
        except Exception as exc:         # tables are still useful without a figure
            print("Skipped %s figure: %s" % (name, exc))

    pd.set_option("display.width", 200)
    print("MAIN RESULTS")
    print(table.to_string(index=False, float_format=lambda v: "%8.2f" % v))
    print()
    print("STATISTICAL COMPARISONS (Mann-Whitney U on validation episodes)")
    print(stats[["metric", "condition_a", "condition_b", "mean_a", "mean_b",
                 "p_value", "effect_size_r"]].to_string(
        index=False, float_format=lambda v: "%10.4g" % v))
    print()
    if len(activity):
        print("PLANNING ACTIVITY")
        print(activity.to_string(index=False))
    print()
    for path in written:
        print("wrote", os.path.relpath(path, REPO_ROOT))


if __name__ == "__main__":
    main()
