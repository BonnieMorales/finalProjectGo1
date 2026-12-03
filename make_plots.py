"""Generate publication-quality figures, 2D trajectories, and robustness plots for Go1 PPO."""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from go1_environment_ppo import (
    RUNS,
    SEEDS,
    max_ep_len,
    split_kwargs,
    make_env,
    load_agent,
    checkpoint_path,
    log_path,
)

# Consistent colorblind-safe palette (Okabe-Ito inspired) and display labels
STYLE = {
    "full":        {"label": "Full (Shaped, w_vel=4)", "color": "#0072B2"},
    "no_shaping":  {"label": "No Shaping (Tutorial)",  "color": "#D55E00"},
    "w_vel1":      {"label": "w_vel = 1",              "color": "#009E73"},
    "w_vel2":      {"label": "w_vel = 2",              "color": "#E69F00"},
    "no_obs_norm": {"label": "No Obs Norm",            "color": "#CC79A7"},
    "full_dr":     {"label": "Full + Domain Rand.",    "color": "#56B4E9"},
}

OUT_DIR = "PPO_figs"


def configure_matplotlib():
    """Apply clean ICML/slide-ready Matplotlib styling."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "legend.edgecolor": "#CCCCCC",
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def clamp_yerr(means, stds, low=0.0, high=100.0):
    """Clamp symmetric error bars so mean ± std stays within [low, high].

    Args:
        means: Sequence or array of mean values.
        stds: Sequence or array of standard deviations.
        low: Minimum valid value for the metric.
        high: Maximum valid value for the metric.

    Returns:
        2D array of shape (2, N) with [lower_err, upper_err] for Matplotlib yerr.
    """
    means = np.asarray(means, dtype=float)
    stds = np.asarray(stds, dtype=float)
    lower = np.minimum(stds, np.maximum(means - low, 0.0))
    upper = np.minimum(stds, np.maximum(high - means, 0.0))
    return np.vstack([lower, upper])


def rollout_trajectory(run_name, seed, episode_seed=101):
    """Roll out a deterministic policy and record its 2D trunk (x, y) path.

    Args:
        run_name: Key in RUNS.
        seed: Training seed index.
        episode_seed: Reset seed for reproducible nominal evaluation.

    Returns:
        Tuple of (xs, ys, fell) where xs and ys are 1D NumPy arrays in meters
        and fell is True if the episode terminated early.
    """
    env_kw, _ = split_kwargs(RUNS[run_name])
    env_kw.pop("friction_range", None)
    env_kw.pop("mass_range", None)

    env = make_env(**env_kw)
    agent = load_agent(run_name, seed)
    u = env.unwrapped

    state, _ = env.reset(seed=episode_seed)
    xs = [float(u.data.qpos[0])]
    ys = [float(u.data.qpos[1])]
    fell = False

    for _ in range(max_ep_len):
        with torch.no_grad():
            obs_t = torch.FloatTensor(agent.obs_norm(state))
            action = agent.policy_old.actor(obs_t).numpy()
        state, _, terminated, truncated, _ = env.step(action)
        xs.append(float(u.data.qpos[0]))
        ys.append(float(u.data.qpos[1]))
        if terminated:
            fell = True
            break
        if truncated:
            break

    env.close()
    return np.array(xs), np.array(ys), fell


def plot_2d_trajectories(episode_seed=101):
    """Plot top-down 2D robot trajectories (x vs. y) across all trained seeds."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
    panels = [
        (["full", "no_shaping"], "Main Comparison: Shaped vs. Non-Shaped"),
        (["full", "w_vel1", "full_dr", "no_obs_norm"], "Ablations & Domain Randomization"),
    ]

    for ax, (run_list, title) in zip(axes, panels):
        ax.axhspan(-1.0, 1.0, color="#EAEAEA", alpha=0.6, zorder=0, label="±1 m corridor")
        ax.axhline(0.0, color="#555555", linestyle=":", linewidth=1.0, zorder=1)

        for run_name in run_list:
            color = STYLE[run_name]["color"]
            label_used = False
            for s in SEEDS:
                if not os.path.exists(checkpoint_path(run_name, s)):
                    continue
                xs, ys, fell = rollout_trajectory(run_name, s, episode_seed=episode_seed)
                lbl = STYLE[run_name]["label"] if not label_used else None
                ax.plot(xs, ys, color=color, linewidth=2.0, alpha=0.85, label=lbl, zorder=3)
                label_used = True

                marker = "x" if fell else "^"
                ax.scatter(
                    xs[-1], ys[-1], color=color, marker=marker, s=55,
                    linewidths=1.8, zorder=4
                )

        ax.scatter([0], [0], color="black", marker="o", s=50, zorder=5, label="Start (0, 0)")
        ax.set_title(title)
        ax.set_xlabel("Forward Distance x (m)")
        ax.grid(True)
        ax.legend(loc="upper left", fontsize=9)

    axes[0].set_ylabel("Lateral Position y (m)")
    fig.suptitle(
        "Unitree Go1 Top-Down 2D Trajectories (All 5 Seeds | ▲ = 1000 steps, × = Fall)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out = os.path.join(OUT_DIR, "fig1_trajectories_2d.png")
    plt.savefig(out)
    plt.close()
    print("saved", out)


def _plot_curve_panel(ax, run_names, col, ylabel):
    """Helper to plot mean ± std learning curves on a given axis."""
    for run_name in run_names:
        curves = [
            pd.read_csv(log_path(run_name, s))
            for s in SEEDS
            if os.path.exists(log_path(run_name, s))
        ]
        if not curves or any(col not in c.columns for c in curves):
            continue
        max_t = min(c["timestep"].max() for c in curves)
        grid = np.linspace(0, max_t, 250)
        ys = np.array([
            np.interp(grid, c["timestep"], c[col].rolling(25, min_periods=1).mean())
            for c in curves
        ])
        color = STYLE[run_name]["color"]
        label = f"{STYLE[run_name]['label']} (n={len(curves)})"
        ax.plot(grid / 1e6, ys.mean(0), color=color, linewidth=2.2, label=label)
        ax.fill_between(
            grid / 1e6,
            ys.mean(0) - ys.std(0),
            ys.mean(0) + ys.std(0),
            color=color,
            alpha=0.2,
        )
    ax.set_xlabel("Timesteps (×10⁶)")
    ax.set_ylabel(ylabel)
    ax.grid(True)
    ax.legend(fontsize=9)


def plot_main_shaping_vs_noshaping(df):
    """Dedicated main-experiment figure comparing full (shaped) vs. no_shaping."""
    fig = plt.figure(figsize=(14, 7.5))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.35)

    ax_v = fig.add_subplot(gs[0, 0:2])
    ax_l = fig.add_subplot(gs[0, 2:4])
    _plot_curve_panel(ax_v, ["full", "no_shaping"], "velocity", "Forward Velocity (m/s)")
    ax_v.set_title("Training Velocity (Reward-Invariant)")
    _plot_curve_panel(ax_l, ["full", "no_shaping"], "length", "Episode Length (steps)")
    ax_l.set_title("Training Survival Length")

    sub = df[df["run"].isin(["full", "no_shaping"])].copy()
    sub["no_fall_pct"] = sub["no_fall"] * 100.0
    metric_specs = [
        ("speed",       "Forward Speed (m/s)",        "Speed (higher = faster)"),
        ("lat_drift",   "Mean Lateral Drift |y| (m)", "Straightness (lower = better)"),
        ("no_fall_pct", "No-Fall Survival (%)",       "Reliability (higher = better)"),
        ("act_smooth",  "Action Smoothness (Δa²)",    "Smoothness (lower = better)"),
    ]

    runs_order = ["full", "no_shaping"]
    short_labels = ["Full\n(Shaped)", "No\nShaping"]
    rng = np.random.default_rng(0)

    for idx, (col, ylabel, title) in enumerate(metric_specs):
        ax = fig.add_subplot(gs[1, idx])
        means = [sub[sub["run"] == r][col].mean() for r in runs_order]
        stds = [sub[sub["run"] == r][col].std() for r in runs_order]
        colors = [STYLE[r]["color"] for r in runs_order]

        if col == "no_fall_pct":
            yerr = clamp_yerr(means, stds, 0.0, 100.0)
        else:
            yerr = clamp_yerr(means, stds, 0.0, np.inf)

        ax.bar(
            [0, 1], means, yerr=yerr, capsize=5, width=0.55,
            color=colors, alpha=0.8, edgecolor="black", linewidth=0.8,
            error_kw={"linewidth": 1.3},
        )
        for i, r in enumerate(runs_order):
            vals = sub[sub["run"] == r][col].values
            jitter = rng.uniform(-0.1, 0.1, size=len(vals))
            ax.scatter(
                np.full_like(vals, i, dtype=float) + jitter, vals,
                color="black", s=24, alpha=0.75, zorder=5
            )
        ax.set_xticks([0, 1])
        ax.set_xticklabels(short_labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10.5)
        if col == "no_fall_pct":
            ax.set_ylim(0, 108)
        ax.grid(True, axis="y")

    fig.suptitle(
        "Main Experiment: Effect of Reward Shaping on Unitree Go1 Locomotion",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    out = os.path.join(OUT_DIR, "fig2_main_shaping_vs_noshaping.png")
    plt.savefig(out)
    plt.close()
    print("saved", out)


def plot_ablation_metrics(df):
    """6-panel bar + seed-scatter comparison across all runs in results.csv."""
    runs_order = [
        r for r in ["full", "full_dr", "w_vel1", "w_vel2", "no_shaping", "no_obs_norm"]
        if r in df["run"].unique()
    ]
    short_names = {
        "full": "full",
        "full_dr": "full_dr",
        "w_vel1": "w_vel1",
        "w_vel2": "w_vel2",
        "no_shaping": "no_shape",
        "no_obs_norm": "no_norm",
    }

    df = df.copy()
    df["no_fall_pct"] = df["no_fall"] * 100.0
    panels = [
        ("speed",       "Forward Velocity (m/s)",     "mean",   "Forward Speed ↑"),
        ("no_fall_pct", "No-Fall Survival (%)",       "mean",   "No-Fall Survival ↑"),
        ("lat_drift",   "Mean Lateral Drift |y| (m)", "mean",   "Lateral Drift |y| ↓"),
        ("rms_roll",    "RMS Trunk Roll (°)",         "mean",   "Postural Roll ↓"),
        ("act_smooth",  "Action Smoothness (Δa²)",    "mean",   "Action Jitter ↓"),
        ("cot",         "Cost of Transport (Median)", "median", "Energy Efficiency (CoT) ↓"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    rng = np.random.default_rng(42)

    for ax, (col, ylabel, agg, title) in zip(axes.flat, panels):
        x = np.arange(len(runs_order))
        colors = [STYLE[r]["color"] for r in runs_order]

        if agg == "mean":
            heights = [df[df["run"] == r][col].mean() for r in runs_order]
            stds = [df[df["run"] == r][col].std() for r in runs_order]
            hi = 100.0 if col == "no_fall_pct" else np.inf
            errs = clamp_yerr(heights, stds, 0.0, hi)
            ax.bar(x, heights, yerr=errs, capsize=4, color=colors, alpha=0.82,
                   edgecolor="black", linewidth=0.8)
            if col == "no_fall_pct":
                ax.set_ylim(0, 108)
        else:
            heights = [df[df["run"] == r][col].median() for r in runs_order]
            q25 = [df[df["run"] == r][col].quantile(0.25) for r in runs_order]
            q75 = [df[df["run"] == r][col].quantile(0.75) for r in runs_order]
            errs = [np.array(heights) - np.array(q25), np.array(q75) - np.array(heights)]
            ax.bar(x, heights, yerr=errs, capsize=4, color=colors, alpha=0.82,
                   edgecolor="black", linewidth=0.8)
            ax.set_ylim(0, min(df[col].max() * 1.1, 6.0))

        for i, r in enumerate(runs_order):
            vals = df[df["run"] == r][col].values
            jitter = rng.uniform(-0.14, 0.14, size=len(vals))
            ax.scatter(x[i] + jitter, vals, color="black", s=20, alpha=0.7, zorder=5)

        ax.set_xticks(x)
        ax.set_xticklabels([short_names[r] for r in runs_order], rotation=20, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, axis="y")

    fig.suptitle(
        "All Ablations: Reward-Invariant Gait & Efficiency Metrics (5 Seeds)",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout()
    out = os.path.join(OUT_DIR, "fig3_ablation_metrics.png")
    plt.savefig(out)
    plt.close()
    print("saved", out)


def plot_pareto_tradeoffs(df):
    """2-panel trade-off scatter: Speed vs. Survival and Speed vs. Lateral Drift."""
    df = df.copy()
    df["no_fall_pct"] = df["no_fall"] * 100.0
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    offsets_left = {
        "full": (-30, -16),
        "full_dr": (8, 8),
        "w_vel1": (8, 6),
        "w_vel2": (8, -14),
        "no_shaping": (8, 6),
        "no_obs_norm": (-68, 8),
    }
    offsets_right = {
        "full": (8, -4),
        "full_dr": (8, 6),
        "w_vel1": (8, 6),
        "w_vel2": (8, -16),
        "no_shaping": (8, 6),
        "no_obs_norm": (-76, 6),
    }

    specs = [
        (axes[0], "no_fall_pct", "No-Fall Survival (%)",
         "Speed vs. Stability Trade-Off (Top-Right = Better)", offsets_left),
        (axes[1], "lat_drift",   "Mean Lateral Drift |y| (m)",
         "Speed vs. Straightness (Bottom-Right = Better)", offsets_right),
    ]

    for ax, ycol, ylabel, title, offsets in specs:
        for run_name in STYLE:
            sub = df[df["run"] == run_name]
            if sub.empty:
                continue
            xm, xs = sub["speed"].mean(), sub["speed"].std()
            ym, ys = sub[ycol].mean(), sub[ycol].std()
            color = STYLE[run_name]["color"]

            hi = 100.0 if ycol == "no_fall_pct" else np.inf
            yerr = clamp_yerr([ym], [ys], 0.0, hi)

            ax.errorbar(
                xm, ym, xerr=xs, yerr=yerr, fmt="o", markersize=9,
                color=color, ecolor=color, elinewidth=1.4, capsize=4,
                markeredgecolor="black", markeredgewidth=0.9,
                label=STYLE[run_name]["label"],
            )
            ax.annotate(
                run_name, (xm, ym), textcoords="offset points",
                xytext=offsets.get(run_name, (8, 6)),
                fontsize=9, fontweight="bold", color=color
            )

        ax.set_xlabel("Mean Forward Velocity (m/s)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True)

    axes[0].set_ylim(-5, 108)
    axes[1].legend(loc="upper left", fontsize=8.5)
    plt.tight_layout()
    out = os.path.join(OUT_DIR, "fig4_pareto_tradeoffs.png")
    plt.savefig(out)
    plt.close()
    print("saved", out)


def plot_ablation_learning_curves():
    """Clean 3x2 reward-invariant learning curves for the three remaining ablations."""
    groups = [
        (["w_vel1", "w_vel2", "full"], "Velocity Weight Sweep"),
        (["full", "no_obs_norm"],      "Observation Normalization"),
        (["full", "full_dr"],          "Nominal vs. Domain Randomization"),
    ]

    fig, axes = plt.subplots(3, 2, figsize=(13, 11), sharex=True)
    for row, (run_list, title) in enumerate(groups):
        _plot_curve_panel(axes[row, 0], run_list, "velocity", "Forward Velocity (m/s)")
        axes[row, 0].set_title(f"{title} — Velocity")
        _plot_curve_panel(axes[row, 1], run_list, "length", "Episode Length (steps)")
        axes[row, 1].set_title(f"{title} — Survival Length")

    fig.suptitle(
        "Ablation Learning Curves (Mean ± Std Across 5 Seeds)",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout()
    out = os.path.join(OUT_DIR, "fig5_ablation_learning_curves.png")
    plt.savefig(out)
    plt.close()
    print("saved", out)


def plot_robustness_detailed(csv_path="robustness.csv"):
    """2x3 publication figure: Survival (%) and Forward Speed across 3 perturbations."""
    df = pd.read_csv(csv_path)
    run_order = [r for r in ["full", "full_dr", "w_vel1", "no_shaping"] if r in df["run"].unique()]

    sweeps = [
        ("extra_mass",     "Added Trunk Payload (kg)",   0.0, (0.0, 3.0)),
        ("push_vel",       "Lateral Push Impulse (m/s)", 0.0, None),
        ("friction_scale", "Friction Multiplier",        1.0, (0.4, 1.2)),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5), sharex="col")

    for col_idx, (sweep, xlabel, nom_val, dr_range) in enumerate(sweeps):
        sub = df[df["sweep"] == sweep]
        for row_idx, (metric, ylabel, scale) in enumerate([
            ("survival", "No-Fall Survival (%)", 100.0),
            ("speed",    "Forward Velocity (m/s)", 1.0),
        ]):
            ax = axes[row_idx, col_idx]
            if dr_range is not None:
                ax.axvspan(
                    dr_range[0], dr_range[1], color="#56B4E9", alpha=0.12,
                    label="DR train range" if (row_idx == 0 and col_idx == 0) else None,
                )
            ax.axvline(nom_val, color="#444444", linestyle=":", linewidth=1.2)

            for r in run_order:
                rsub = sub[sub["run"] == r]
                g = rsub.groupby("value")[metric].agg(["mean", "std"]).reset_index()
                y = g["mean"] * scale
                s = g["std"] * scale
                color = STYLE[r]["color"]
                ax.plot(
                    g["value"], y, marker="o", linewidth=2.2, color=color,
                    label=STYLE[r]["label"] if (row_idx == 0 and col_idx == 0) else None,
                )
                lo = np.clip(y - s, 0, 100) if scale == 100.0 else (y - s)
                hi = np.clip(y + s, 0, 100) if scale == 100.0 else (y + s)
                ax.fill_between(g["value"], lo, hi, color=color, alpha=0.18)

            ax.grid(True)
            if col_idx == 0:
                ax.set_ylabel(ylabel)
            if row_idx == 1:
                ax.set_xlabel(xlabel)
            if row_idx == 0:
                ax.set_ylim(-5, 108)
                ax.set_title(xlabel.split(" (")[0])

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=len(labels),
        bbox_to_anchor=(0.5, 1.02), frameon=True,
    )
    fig.suptitle(
        "Zero-Shot Robustness Evaluation (5 Seeds, Mean ± Std | Dotted = Nominal)",
        fontsize=13,
        fontweight="bold",
        y=1.07,
    )
    plt.tight_layout()
    out = os.path.join(OUT_DIR, "fig6_robustness.png")
    plt.savefig(out)
    plt.close()
    print("saved", out)

def rollout_perturbed_trajectory(
    run_name,
    seed,
    extra_mass=0.0,
    push_vel=0.0,
    friction_scale=1.0,
    push_interval=100,
    episode_seed=201,
):
    """Roll out a deterministic policy under physics perturbations and record (x, y).

    Args:
        run_name: Key in RUNS.
        seed: Training seed index.
        extra_mass: Added trunk mass in kg.
        push_vel: Alternating lateral velocity impulse in m/s.
        friction_scale: Multiplier applied to all geom friction coefficients.
        push_interval: Steps between lateral pushes.
        episode_seed: Reset seed (201 matches the first eval_perturbed episode).

    Returns:
        Tuple of (xs, ys, fell, push_pts) where push_pts is a list of (x, y)
        coordinates where impulses were applied.
    """
    env_kw, _ = split_kwargs(RUNS[run_name])
    env_kw.pop("friction_range", None)
    env_kw.pop("mass_range", None)

    env = make_env(**env_kw)
    agent = load_agent(run_name, seed)
    u = env.unwrapped

    # Apply perturbation to nominal physics (env is Go1Env)
    u.model.geom_friction[:, 0] = env.base_friction[:, 0] * friction_scale
    u.model.body_mass[1] = env.base_trunk_mass + extra_mass

    state, _ = env.reset(seed=episode_seed)
    xs = [float(u.data.qpos[0])]
    ys = [float(u.data.qpos[1])]
    push_pts = []
    fell = False

    for t in range(1, max_ep_len + 1):
        if push_vel > 0.0 and t % push_interval == 0:
            sign = 1.0 if (t // push_interval) % 2 == 0 else -1.0
            u.data.qvel[1] += sign * push_vel
            push_pts.append((float(u.data.qpos[0]), float(u.data.qpos[1])))

        with torch.no_grad():
            obs_t = torch.FloatTensor(agent.obs_norm(state))
            action = agent.policy_old.actor(obs_t).numpy()

        state, _, terminated, truncated, _ = env.step(action)
        xs.append(float(u.data.qpos[0]))
        ys.append(float(u.data.qpos[1]))

        if terminated:
            fell = True
            break
        if truncated:
            break

    env.close()
    return np.array(xs), np.array(ys), fell, push_pts


def plot_robustness_trajectories(
    run_names=("full", "full_dr", "w_vel1", "no_shaping"),
    episode_seed=201,
    out_name="fig7_robustness_trajectories_2d.png",
):
    """Plot 3-panel top-down 2D trajectories under payload, push, and friction tests."""
    scenarios = [
        ("Added Payload (+2.0 kg)",       dict(extra_mass=2.0)),
        ("Lateral Push (1.0 m/s)",        dict(push_vel=1.0)),
        ("Slippery Floor (0.5× Friction)", dict(friction_scale=0.5)),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), sharey=True)

    for idx, (ax, (title, pert_kw)) in enumerate(zip(axes, scenarios)):
        ax.axhspan(
            -1.0, 1.0, color="#EAEAEA", alpha=0.6, zorder=0,
            label="±1 m corridor" if idx == 0 else None,
        )
        ax.axhline(0.0, color="#555555", linestyle=":", linewidth=1.0, zorder=1)

        for run_name in run_names:
            color = STYLE[run_name]["color"]
            label_used = False
            for s in SEEDS:
                if not os.path.exists(checkpoint_path(run_name, s)):
                    continue
                xs, ys, fell, _ = rollout_perturbed_trajectory(
                    run_name, s, episode_seed=episode_seed, **pert_kw
                )
                lbl = STYLE[run_name]["label"] if (idx == 0 and not label_used) else None
                ax.plot(xs, ys, color=color, linewidth=1.8, alpha=0.82, label=lbl, zorder=3)
                label_used = True

                marker = "x" if fell else "^"
                ax.scatter(
                    xs[-1], ys[-1], color=color, marker=marker, s=50,
                    linewidths=1.6, zorder=4,
                )

        ax.scatter(
            [0], [0], color="black", marker="o", s=45, zorder=5,
            label="Start (0, 0)" if idx == 0 else None,
        )
        ax.set_title(title)
        ax.set_xlabel("Forward Distance x (m)")
        ax.grid(True)

    axes[0].set_ylabel("Lateral Position y (m)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=len(labels),
        bbox_to_anchor=(0.5, 1.03), frameon=True, fontsize=9.5,
    )
    fig.suptitle(
        "Robustness Top-Down 2D Trajectories (All 5 Seeds | ▲ = 1000 steps, × = Fall)",
        fontsize=13,
        fontweight="bold",
        y=1.09,
    )
    plt.tight_layout()
    out = os.path.join(OUT_DIR, out_name)
    plt.savefig(out)
    plt.close()
    print("saved", out)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    configure_matplotlib()

    if not os.path.exists("results.csv"):
        raise FileNotFoundError("Run `python evaluate.py --no-video` first to generate results.csv.")

    df_results = pd.read_csv("results.csv")
    plot_2d_trajectories(episode_seed=101)
    plot_main_shaping_vs_noshaping(df_results)
    plot_ablation_metrics(df_results)
    plot_pareto_tradeoffs(df_results)
    plot_ablation_learning_curves()

    plot_robustness_trajectories()
    # Optional cleaner 2-policy version specifically for your DR slide:
    plot_robustness_trajectories(
        run_names=("full", "full_dr"),
        out_name="fig7b_dr_vs_full_trajectories_2d.png",
    )

    if os.path.exists("robustness.csv"):
        plot_robustness_detailed("robustness.csv")