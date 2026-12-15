"""
Analysis and figure generation for the BIOE70077 coursework reproduction of

    Hettiarachchi et al. (2024), "G2P2C - A modular reinforcement learning
    algorithm for glucose control by glucose prediction and planning in
    Type 1 Diabetes", Biomedical Signal Processing and Control 90, 105839.

This script does NOT re-implement any metric. It calls the authors' own
`visualiser.statistics.new_time_in_range` (and `new_risk_index`) on the raw
CGM traces written by each run, so the numbers match the definitions used in
the published paper.

Why recompute rather than read the logged summary columns:
`agents/ppo/worker.py` logs its summary using `utils.core.time_in_range`,
which bins severe hypoglycaemia at <=50 mg/dL and severe hyperglycaemia at
>300 mg/dL. The paper reports severe hypoglycaemia at <54 mg/dL and severe
hyperglycaemia at >250 mg/dL, which is what
`visualiser/statistics.py:new_time_in_range` implements (the authors label it
"slightly modified/latest way to calc the medical metrics"). Time in range
(70-180) is identical under both, but the severe bands are not.

Usage (from the repository root, with the g2p2c environment active):

    python analysis/make_figures.py --runs ppo_adol0_s1 ppo_adol0_s2 ppo_adol0_s3 --label PPO

Outputs are written to results_summary/.
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Make the repository root importable so the authors' visualiser can be used.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from visualiser.statistics import new_time_in_range  # authors' own metric code

RESULTS_DIR = os.path.join(REPO_ROOT, "results")
OUT_DIR = os.path.join(REPO_ROOT, "results_summary")

# Validation workers are created with ids starting at 6000; the periodic
# testing workers used during training start at 5000 (see agents/ppo/ppo.py).
VALIDATION_PREFIX = "logs_worker_6"
TESTING_PREFIX = "testing_episode_summary_5"

TARGET_LOW, TARGET_HIGH = 70, 180


def validation_metrics(run):
    """Recompute the paper's metrics for every validation episode of one run."""
    pattern = os.path.join(RESULTS_DIR, run, "testing", "data", VALIDATION_PREFIX + "*.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError("No validation logs found for run '%s' (looked in %s)" % (run, pattern))

    # The episode summary files carry the total reward, which is the per-subject
    # metric the paper reports in its Table 4.
    reward_lookup = {}
    for summary_path in sorted(glob.glob(os.path.join(
            RESULTS_DIR, run, "testing", "data", "testing_episode_summary_6*.csv"))):
        worker_id = os.path.basename(summary_path).split("_")[-1].replace(".csv", "")
        sdf = pd.read_csv(summary_path)
        for _, srow in sdf.iterrows():
            reward_lookup[(worker_id, srow["epi"])] = srow["reward"]

    rows = []
    for path in files:
        worker_id = os.path.basename(path).split("_")[-1].replace(".csv", "")
        df = pd.read_csv(path)
        for episode, chunk in df.groupby("epi"):
            cgm = chunk["cgm"].tolist()
            normo, hypo, sev_hypo, hyper, lbgi, hbgi, ri, sev_hyper = new_time_in_range(
                cgm, chunk["meal"].tolist(), chunk["ins"].tolist(), episode, len(chunk)
            )
            rows.append(dict(
                run=run,
                worker=os.path.basename(path),
                episode=episode,
                steps=len(chunk),
                normo=normo,
                hypo=hypo,
                sev_hypo=sev_hypo,
                hyper=hyper,
                sev_hyper=sev_hyper,
                lbgi=lbgi,
                hbgi=hbgi,
                ri=ri,
                mean_cgm=float(np.mean(cgm)),
                total_insulin=float(np.sum(chunk["ins"])),
                reward=reward_lookup.get((worker_id, episode), np.nan),
            ))
    return pd.DataFrame(rows)


def learning_curve(run, test_every, n_training_workers=16, n_step=256):
    """Mean and sd of time in range across testing workers, per evaluation round.

    The authors' visualiser assumes one evaluation round per rollout. This
    reproduction evaluates every `test_every` rollouts to fit the compute
    budget, so the environment-step axis is scaled accordingly.
    """
    pattern = os.path.join(RESULTS_DIR, run, "testing", "data", TESTING_PREFIX + "*.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError("No testing logs found for run '%s'" % run)

    series = [pd.read_csv(f)["normo"].values for f in files]
    n = min(len(s) for s in series)
    arr = np.array([s[:n] for s in series])
    steps = np.arange(n) * test_every * n_training_workers * n_step
    return steps, arr.mean(axis=0), arr.std(axis=0)


def example_day(run, worker=6000):
    """One validation day's CGM trace, for a qualitative figure."""
    path = os.path.join(RESULTS_DIR, run, "testing", "data", "logs_worker_%d.csv" % worker)
    df = pd.read_csv(path)
    df = df[df["epi"] == df["epi"].iloc[0]]
    return df


def plot_learning_curves(runs, label, test_every):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    per_run = []
    for run in runs:
        steps, mean, _ = learning_curve(run, test_every)
        per_run.append(mean)
        ax.plot(steps / 1000.0, mean, alpha=0.35, lw=1.0)

    n = min(len(m) for m in per_run)
    stacked = np.array([m[:n] for m in per_run])
    steps, _, _ = learning_curve(runs[0], test_every)
    steps = steps[:n] / 1000.0
    mean, sd = stacked.mean(axis=0), stacked.std(axis=0)

    ax.plot(steps, mean, color="#2b6cb0", lw=2.0, label="%s (mean of %d seeds)" % (label, len(runs)))
    ax.fill_between(steps, mean - sd, mean + sd, color="#2b6cb0", alpha=0.20, label="+/- 1 sd")
    ax.set_xlabel("Environment steps (thousands)")
    ax.set_ylabel("Time in range 70-180 mg/dL (%)")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title("Training progress, adolescent#001")
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "learning_curve_%s.png" % label.lower())
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_example_day(run, label):
    df = example_day(run)
    hours = df["t"].values * 5.0 / 60.0

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 5.2), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    ax1.axhspan(TARGET_LOW, TARGET_HIGH, color="#9ae6b4", alpha=0.45, label="Target 70-180")
    ax1.plot(hours, df["cgm"], color="#2b6cb0", lw=1.5, label="CGM")
    ax1.axhline(54, ls="--", color="#c53030", lw=1.0)
    ax1.axhline(250, ls="--", color="#c53030", lw=1.0)
    for _, meal in df[df["meal"] > 0].iterrows():
        ax1.axvline(meal["t"] * 5.0 / 60.0, color="#d69e2e", lw=1.2, alpha=0.9)
    ax1.set_ylabel("Glucose (mg/dL)")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(alpha=0.3)
    ax1.set_title("Example validation day, %s, adolescent#001" % label)

    ax2.plot(hours, df["ins"], color="#6b46c1", lw=1.2)
    ax2.set_ylabel("Insulin (U)")
    ax2.set_xlabel("Time (hours)")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    out = os.path.join(OUT_DIR, "example_day_%s.png" % label.lower())
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True,
                        help="Run folder names inside results/, one per seed.")
    parser.add_argument("--label", default="PPO",
                        help="Short name for this condition, used in filenames and titles.")
    parser.add_argument("--test-every", type=int, default=5,
                        help="Value of TEST_EVERY used in agents/ppo/ppo.py for these runs.")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    per_episode = pd.concat([validation_metrics(r) for r in args.runs], ignore_index=True)
    episodes_path = os.path.join(OUT_DIR, "validation_episodes_%s.csv" % args.label.lower())
    per_episode.to_csv(episodes_path, index=False)

    metrics = ["normo", "hypo", "sev_hypo", "hyper", "sev_hyper", "lbgi", "hbgi", "ri",
               "mean_cgm", "total_insulin", "reward"]

    # Per-seed means, then mean and sd across seeds: seeds are the unit of
    # replication, so the sd reported here is between-seed variability.
    by_seed = per_episode.groupby("run")[metrics].mean()
    summary = pd.DataFrame({
        "metric": metrics,
        "mean_across_seeds": by_seed[metrics].mean().values,
        "sd_across_seeds": by_seed[metrics].std().values,
        "pooled_episode_sd": per_episode[metrics].std().values,
    })
    summary_path = os.path.join(OUT_DIR, "summary_%s.csv" % args.label.lower())
    summary.to_csv(summary_path, index=False)

    by_seed_path = os.path.join(OUT_DIR, "per_seed_%s.csv" % args.label.lower())
    by_seed.to_csv(by_seed_path)

    # Episodes that terminated before the full 288-step day are failures.
    failures = (per_episode["steps"] < 288).sum()

    curve_path = plot_learning_curves(args.runs, args.label, args.test_every)
    day_path = plot_example_day(args.runs[0], args.label)

    print("Condition: %s   seeds: %s" % (args.label, ", ".join(args.runs)))
    print("Validation episodes analysed: %d" % len(per_episode))
    print("Failed episodes (ended before 288 steps): %d (%.1f%%)"
          % (failures, 100.0 * failures / len(per_episode)))
    print()
    print(summary.to_string(index=False, float_format=lambda v: "%8.2f" % v))
    print()
    print("Reference, Hettiarachchi et al. (2024) Table 4, PPO on Adolescent0:")
    print("    total reward 280.79 +/- 14.79 (800,000 steps, 1,500 evaluation simulations)")
    print("Reference, Table 3, PPO adolescent cohort (10 subjects): TIR 63.72 +/- 13.95 %")
    print()
    for path in (summary_path, by_seed_path, episodes_path, curve_path, day_path):
        print("wrote", os.path.relpath(path, REPO_ROOT))


if __name__ == "__main__":
    main()
