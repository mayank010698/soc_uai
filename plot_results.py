"""
Plotting script for rebuttal figures. Pulls runs from wandb API.

Usage:
  python plot_results.py --figure uniform_curves \
      --project soc_ou_wallclock \
      --runs ou_wallclock_adam ou_wallclock_ngd_cg20 \
      --out /tmp/figs

  python plot_results.py --figure wallclock \
      --project soc_ou_wallclock \
      --out /tmp/figs

  python plot_results.py --figure line_search \
      --project soc_ou_wallclock \
      --run ou_wallclock_ngd_cg20 \
      --out /tmp/figs

  python plot_results.py --figure monotonicity \
      --project soc_ou_wallclock \
      --runs ou_wallclock_adam ou_wallclock_ngd_cg20 \
      --out /tmp/figs

  python plot_results.py --figure seeds_table \
      --project soc_ou_seeds \
      --out /tmp/figs
"""

import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import wandb

ENTITY = os.environ.get("WANDB_ENTITY", "mayank98shri")
WANDB_API_KEY = os.environ.get("WANDB_API_KEY", None)

COLOR = {
    "adam": "#2196F3",
    "adam_lr1e-05": "#2196F3",
    "ngd_cg5": "#FF9800",
    "ngd_cg10": "#4CAF50",
    "ngd_cg15": "#9C27B0",
    "ngd_cg20": "#F44336",
}
LABEL = {
    "adam": "AM (Adam)",
    "adam_lr1e-05": "AM (Adam)",
    "ngd_cg5": "FAM CG-5",
    "ngd_cg10": "FAM CG-10",
    "ngd_cg15": "FAM CG-15",
    "ngd_cg20": "FAM CG-20",
}


def fetch_run(api, project, run_name):
    runs = api.runs(f"{ENTITY}/{project}", filters={"display_name": run_name})
    runs = list(runs)
    if not runs:
        raise ValueError(f"Run '{run_name}' not found in {ENTITY}/{project}")
    return runs[0]


def run_to_df(run, keys):
    history = run.scan_history(keys=keys + ["_step"])
    rows = list(history)
    if not rows:
        return {}
    result = {"step": np.array([r.get("_step", i) for i, r in enumerate(rows)])}
    for k in keys:
        result[k] = np.array([r.get(k, np.nan) for r in rows], dtype=float)
    return result


def smooth(x, w=10):
    """Simple moving average."""
    if len(x) < w:
        return x
    kernel = np.ones(w) / w
    return np.convolve(x, kernel, mode="valid")


def figure_uniform_curves(api, project, run_names, out_dir):
    """#2: Replot cost and L2 curves over uniform iteration range."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for name in run_names:
        key = name.split("_wallclock_")[-1] if "_wallclock_" in name else name
        color = COLOR.get(key, None)
        label = LABEL.get(key, name)
        try:
            run = fetch_run(api, project, name)
        except ValueError as e:
            print(f"  Warning: {e}")
            continue
        data = run_to_df(run, ["costs/cost_mean", "l2_loss"])
        if not data:
            continue
        steps = data["step"]
        axes[0].plot(steps, smooth(data["costs/cost_mean"]), label=label, color=color)
        axes[1].plot(steps, smooth(data["l2_loss"]), label=label, color=color)

    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Control cost")
    axes[0].set_title("Control cost (full range)")
    axes[0].legend()

    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel(r"$L^2$ error vs optimal")
    axes[1].set_title(r"$L^2$ error (full range)")
    axes[1].legend()

    plt.tight_layout()
    path = os.path.join(out_dir, "uniform_training_curves.pdf")
    plt.savefig(path, bbox_inches="tight")
    print(f"Saved {path}")
    plt.close()


def figure_wallclock(api, project, run_names, out_dir):
    """#1: Cost vs wall-clock time."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for name in run_names:
        key = name.split("_wallclock_")[-1] if "_wallclock_" in name else name
        color = COLOR.get(key, None)
        label = LABEL.get(key, name)
        try:
            run = fetch_run(api, project, name)
        except ValueError as e:
            print(f"  Warning: {e}")
            continue
        data = run_to_df(run, ["costs/cost_mean", "l2_loss", "timing/wall_clock_s"])
        if not data:
            continue
        wc = data["timing/wall_clock_s"]
        axes[0].plot(wc, data["costs/cost_mean"], label=label, color=color)
        axes[1].plot(wc, data["l2_loss"], label=label, color=color)

    for ax, ylabel, title in zip(
        axes,
        ["Control cost", r"$L^2$ error vs optimal"],
        ["Cost vs wall-clock time", r"$L^2$ error vs wall-clock time"],
    ):
        ax.set_xlabel("Wall-clock time (s)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()

    plt.tight_layout()
    path = os.path.join(out_dir, "wallclock_comparison.pdf")
    plt.savefig(path, bbox_inches="tight")
    print(f"Saved {path}")
    plt.close()


def figure_line_search(api, project, run_name, out_dir):
    """#6: Line search stability — alpha_used and meas_kl across iterations."""
    try:
        run = fetch_run(api, project, run_name)
    except ValueError as e:
        print(f"  Warning: {e}")
        return
    data = run_to_df(run, ["line_search/alpha_used", "kl/meas_kl", "line_search/accepted"])
    if not data:
        print("  No line search data found.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    steps = data["step"]

    axes[0].plot(steps, data["line_search/alpha_used"], color="#F44336", alpha=0.7)
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel(r"$\alpha$ used")
    axes[0].set_title("Step size (line search)")

    axes[1].semilogy(steps, data["kl/meas_kl"] + 1e-12, color="#9C27B0", alpha=0.7)
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Measured KL")
    axes[1].set_title("KL constraint (measured)")

    axes[2].plot(steps, data["line_search/accepted"], ".", color="#4CAF50", alpha=0.5)
    axes[2].set_xlabel("Iteration")
    axes[2].set_ylabel("Accepted (1/0)")
    axes[2].set_title("Line search acceptance")
    axes[2].set_ylim(-0.1, 1.1)

    plt.tight_layout()
    path = os.path.join(out_dir, "line_search_stability.pdf")
    plt.savefig(path, bbox_inches="tight")
    print(f"Saved {path}")
    plt.close()


def figure_monotonicity(api, project, run_names, out_dir):
    """#4: L_fp across iterations for AM and FAM."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for name in run_names:
        key = name.split("_wallclock_")[-1] if "_wallclock_" in name else name
        color = COLOR.get(key, None)
        label = LABEL.get(key, name)
        try:
            run = fetch_run(api, project, name)
        except ValueError as e:
            print(f"  Warning: {e}")
            continue
        data = run_to_df(run, ["monotonicity/L_fp", "costs/cost_mean"])
        if not data:
            continue
        # L_fp is only logged at plot_every intervals — filter NaNs
        valid = ~np.isnan(data["monotonicity/L_fp"])
        axes[0].plot(data["step"][valid], data["monotonicity/L_fp"][valid], "o-", label=label, color=color)
        axes[1].plot(data["step"], smooth(data["costs/cost_mean"]), label=label, color=color)

    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel(r"$\mathcal{L}_\mathrm{fp}$ (held-out)")
    axes[0].set_title("Fixed-point objective (fresh batch)")
    axes[0].legend()

    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Control cost")
    axes[1].set_title("Control cost (monotonicity)")
    axes[1].legend()

    plt.tight_layout()
    path = os.path.join(out_dir, "monotonicity.pdf")
    plt.savefig(path, bbox_inches="tight")
    print(f"Saved {path}")
    plt.close()


def figure_seeds_table(api, project, out_dir, n_seeds=7):
    """#3: Summarize mean ± std over seeds for AM and FAM."""
    results = {}
    for method in ["fam", "am"]:
        final_l2 = []
        for seed in range(n_seeds):
            run_name = f"ou_{method}_seed{seed}"
            try:
                run = fetch_run(api, project, run_name)
            except ValueError:
                print(f"  Missing: {run_name}")
                continue
            data = run_to_df(run, ["l2_loss"])
            if not data or np.all(np.isnan(data["l2_loss"])):
                continue
            # Take mean of last 500 iterations
            vals = data["l2_loss"][~np.isnan(data["l2_loss"])]
            final_l2.append(float(np.mean(vals[-500:])))
        results[method] = np.array(final_l2)

    print("\n=== Seeds Table (L2 error, last 500 iters) ===")
    for method, vals in results.items():
        if len(vals) == 0:
            print(f"  {method}: no data")
        else:
            print(f"  {method.upper()}: {vals.mean():.4f} ± {vals.std():.4f}  (n={len(vals)})")

    # Bar chart
    fig, ax = plt.subplots(figsize=(5, 4))
    methods = [m for m in ["am", "fam"] if m in results and len(results[m]) > 0]
    means = [results[m].mean() for m in methods]
    stds = [results[m].std() for m in methods]
    colors = [COLOR["adam"], COLOR["ngd_cg20"]]
    labels = [LABEL["adam"], LABEL["ngd_cg20"]]
    ax.bar(labels, means, yerr=stds, capsize=5, color=colors[:len(methods)], alpha=0.8)
    ax.set_ylabel(r"$L^2$ error vs optimal")
    ax.set_title(f"OU: mean ± std over {n_seeds} seeds")
    plt.tight_layout()
    path = os.path.join(out_dir, "seeds_summary.pdf")
    plt.savefig(path, bbox_inches="tight")
    print(f"Saved {path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--figure", required=True,
                        choices=["uniform_curves", "wallclock", "line_search",
                                 "monotonicity", "seeds_table"])
    parser.add_argument("--project", required=True)
    parser.add_argument("--runs", nargs="*", default=[])
    parser.add_argument("--run", default=None)
    parser.add_argument("--out", default="/tmp/figs")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    api = wandb.Api(api_key=WANDB_API_KEY)

    if args.figure == "uniform_curves":
        figure_uniform_curves(api, args.project, args.runs, args.out)
    elif args.figure == "wallclock":
        runs = args.runs or [
            "ou_wallclock_adam", "ou_wallclock_ngd_cg5",
            "ou_wallclock_ngd_cg10", "ou_wallclock_ngd_cg15", "ou_wallclock_ngd_cg20",
        ]
        figure_wallclock(api, args.project, runs, args.out)
    elif args.figure == "line_search":
        run = args.run or "ou_wallclock_ngd_cg20"
        figure_line_search(api, args.project, run, args.out)
    elif args.figure == "monotonicity":
        runs = args.runs or ["ou_wallclock_adam", "ou_wallclock_ngd_cg20"]
        figure_monotonicity(api, args.project, runs, args.out)
    elif args.figure == "seeds_table":
        figure_seeds_table(api, args.project, args.out)


if __name__ == "__main__":
    main()
