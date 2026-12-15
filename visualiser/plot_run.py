"""Make figures for one finished run in results/<folder_id>.

Usage (from the repo root, in the g2p2c env):
    python visualiser/plot_run.py ppo_adol0_s1
    python visualiser/plot_run.py ppo_adol0_s1 --test_every 5

Figures are saved to results/<folder_id>/figures/ and a metrics table to
results/<folder_id>/figures/validation_metrics.csv.
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_summaries(data_dir, lo, hi):
    frames = []
    for f in sorted(glob.glob(os.path.join(data_dir, "testing_episode_summary_*.csv"))):
        wid = int(os.path.basename(f).split("_")[-1].split(".")[0])
        if lo <= wid < hi:
            df = pd.read_csv(f)
            df["worker"] = wid
            df["eval_idx"] = np.arange(len(df))
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder_id")
    ap.add_argument("--test_every", type=int, default=5,
                    help="rollouts between evaluations (TEST_EVERY in ppo.py)")
    a = ap.parse_args()

    run = os.path.join(ROOT, "results", a.folder_id)
    out = os.path.join(run, "figures")
    os.makedirs(out, exist_ok=True)
    args = json.load(open(os.path.join(run, "args.json")))
    steps_per_rollout = args["n_training_workers"] * args["n_step"]
    title = f"{args['agent'].upper()} | patient {args['patient_id']} | seed {args['seed']}"
    data = os.path.join(run, "testing", "data")

    # 1) Learning curve: evaluation reward vs environment interactions (workers 5000-5999)
    ev = load_summaries(data, 5000, 6000)
    if not ev.empty:
        ev["interactions"] = ev["eval_idx"] * a.test_every * steps_per_rollout
        g = ev.groupby("interactions")
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for ax, col, lab in [(axes[0], "reward", "Total reward (max 288)"),
                             (axes[1], "normo", "Time in range 70-180 (%)")]:
            m, s = g[col].mean(), g[col].std()
            ax.plot(m.index, m.values, marker="o")
            ax.fill_between(m.index, m - s, m + s, alpha=0.25)
            ax.set_xlabel("Environment interactions")
            ax.set_ylabel(lab)
            ax.grid(alpha=0.3)
        axes[0].axhline(288, ls="--", c="grey", lw=1)
        fig.suptitle(f"Learning curve ({title}), mean ± std over {ev['worker'].nunique()} test sims")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "learning_curve.png"), dpi=150)
        plt.close(fig)

    # 2) Training diagnostics from model_log.csv
    ml_path = os.path.join(run, "model_log.csv")
    if os.path.exists(ml_path):
        ml = pd.read_csv(ml_path)
        cols = [c for c in ["pi_loss", "val_loss", "exp_var", "policy_grad", "value_grad"] if c in ml]
        fig, axes = plt.subplots(1, len(cols), figsize=(4 * len(cols), 3.2))
        for ax, c in zip(np.atleast_1d(axes), cols):
            ax.plot(np.arange(len(ml)) * steps_per_rollout, ml[c])
            ax.set_title(c)
            ax.set_xlabel("Interactions")
            ax.grid(alpha=0.3)
        fig.suptitle(f"Training diagnostics ({title})")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "training_diagnostics.png"), dpi=150)
        plt.close(fig)

    # 3) Final validation trials (workers 6000+): distribution of clinical metrics
    val = load_summaries(data, 6000, 10 ** 6)
    if not val.empty:
        val = val.groupby("worker").tail(1)  # one episode per validation worker
        metrics = ["reward", "normo", "hypo", "sev_hypo", "hyper", "sev_hyper", "lgbi", "hgbi", "ri"]
        table = val[metrics].describe().loc[["mean", "std", "min", "max"]]
        table.loc["failures (t<288)"] = (val["t"] < 288).sum()
        table.to_csv(os.path.join(out, "validation_metrics.csv"))
        print(f"Validation over {len(val)} trials:\n{table.round(2).to_string()}\n")

        fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
        for ax, (c, lab) in zip(axes, [("normo", "TIR %"), ("hypo", "Hypo % (<70)"),
                                       ("hyper", "Hyper % (>180)"), ("ri", "Risk index")]):
            ax.boxplot(val[c], showmeans=True)
            ax.set_title(lab)
            ax.set_xticks([])
            ax.grid(alpha=0.3)
        fig.suptitle(f"Validation, {len(val)} simulated days ({title})")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "validation_metrics.png"), dpi=150)
        plt.close(fig)

    # 4) Example day: glucose, insulin and meals for one validation trial
    ex = os.path.join(data, "logs_worker_6000.csv")
    if os.path.exists(ex):
        d = pd.read_csv(ex)
        d = d[d["epi"] == d["epi"].max()]
        hrs = d["t"] * 5 / 60
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                                     gridspec_kw={"height_ratios": [2, 1]})
        a1.axhspan(70, 180, color="green", alpha=0.12, label="Target 70-180")
        a1.axhline(54, c="red", ls=":", lw=1)
        a1.axhline(250, c="red", ls=":", lw=1)
        a1.plot(hrs, d["cgm"], c="k", label="CGM")
        a1.set_ylabel("Glucose (mg/dL)")
        a1b = a1.twinx()
        meals = d[d["meal"] > 0]
        a1b.bar(meals["t"] * 5 / 60, meals["meal"], width=0.08, color="tab:red", alpha=0.6)
        a1b.set_ylabel("Meal carbs (g)", color="tab:red")
        a1.legend(loc="upper left")
        a2.step(hrs, d["ins"], c="tab:blue", where="post")
        a2.set_ylabel("Insulin (U/min)")
        a2.set_xlabel("Time of day (h)")
        for ax in (a1, a2):
            ax.grid(alpha=0.3)
        fig.suptitle(f"Example validation day, trial 6000 ({title})")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "example_day.png"), dpi=150)
        plt.close(fig)

    print("Figures saved to", out)


if __name__ == "__main__":
    main()
