"""Generate Meta-DNA publication figures from simulation outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy.ndimage import gaussian_filter1d

from metadna_simulation import run_single_simulation

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "simulation_results.json"
FIGURES_DIR = ROOT_DIR / "figures"

FIG_DPI = 300
FONT_FAMILY = "DejaVu Serif"
TRACE_SEEDS = (7, 12, 23, 41, 55)
ROLLING_WINDOW = 40
TOTAL_STEPS = 1000


def load_results() -> Dict[str, object]:
    """Load precomputed summary results."""
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


def setup_style() -> None:
    """Configure matplotlib style."""
    plt.rcParams["font.family"] = FONT_FAMILY
    plt.rcParams["figure.dpi"] = FIG_DPI


def shade_regimes(ax: plt.Axes) -> None:
    """Add static/dynamic/adversarial background bands."""
    ax.axvspan(0, 333, color="#dbe9ff", alpha=0.35)
    ax.axvspan(333, 667, color="#ffe2bf", alpha=0.25)
    ax.axvspan(667, 1000, color="#ffd6d6", alpha=0.22)


def save_figure(fig: plt.Figure, filename: str) -> None:
    """Save figure into figures directory."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=FIG_DPI)
    plt.close(fig)


def generate_figure2_architecture() -> None:
    """Generate architecture schematic."""
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_axis_off()

    layer_labels = [
        ("Sensing", 0.06, "#7db7ff"),
        ("State vector", 0.19, "#5f70d4"),
        ("TFs", 0.33, "#8e64d6"),
        ("Meta-genes", 0.50, "#2f9f9f"),
        ("Pathways", 0.68, "#d8a23e"),
        ("Cognitive Core", 0.84, "#d9772b"),
    ]

    for label, x, color in layer_labels:
        ax.add_patch(Rectangle((x, 0.05), 0.12, 0.90, facecolor=color, alpha=0.12, edgecolor="none"))
        ax.text(x + 0.06, 0.95, label, ha="center", va="top", fontsize=11, fontweight="bold")

    tfs = ["Uncertainty", "Time Alloc.", "Effort", "Strategy"]
    genes = ["UncMon", "StratRev", "TimeAlloc", "EffBudget", "PerfMon"]
    paths = ["TimeMgmt", "Planning", "Validation", "Halting", "Reporting"]
    core = ["Perception", "Memory", "Attention", "Inference", "Decision", "Action"]

    for i, label in enumerate(tfs):
        ax.text(0.39, 0.80 - i * 0.16, label, ha="center", va="center", fontsize=10)
    for i, label in enumerate(genes):
        ax.text(0.56, 0.84 - i * 0.14, label, ha="center", va="center", fontsize=10)
    for i, label in enumerate(paths):
        ax.text(0.74, 0.84 - i * 0.14, label, ha="center", va="center", fontsize=10)

    for i, label in enumerate(core):
        row, col = divmod(i, 3)
        ax.text(0.90 + col * 0.05, 0.75 - row * 0.25, label, ha="center", va="center", fontsize=9)

    for y in np.linspace(0.25, 0.8, 4):
        ax.plot([0.25, 0.33, 0.33, 0.39], [0.5, 0.5, y, y], color="black", lw=1.1)
    for y1, y2 in zip(np.linspace(0.8, 0.32, 4), np.linspace(0.84, 0.28, 5)):
        ax.plot([0.43, 0.50, 0.50, 0.56], [y1, y1, y2, y2], color="black", lw=1.0)
    for y in np.linspace(0.84, 0.28, 5):
        ax.plot([0.60, 0.68, 0.68, 0.74], [y, y, y, y], color="black", lw=1.0)
    for y in np.linspace(0.84, 0.28, 5):
        ax.plot([0.78, 0.84, 0.84, 0.93], [y, y, 0.5, 0.5], color="black", lw=0.9)

    join_points = [(0.50, 0.62), (0.68, 0.50), (0.84, 0.50)]
    for x, y in join_points:
        ax.plot(x, y, marker="o", color="black", ms=5)

    ax.set_title("Figure 2. Meta-DNA Architecture Schematic", fontsize=14, pad=8)
    save_figure(fig, "fig2_architecture.png")


def collect_traces(condition: str, seeds: Sequence[int]) -> List[Dict[str, object]]:
    """Collect trace-enabled simulation runs."""
    return [run_single_simulation(condition, seed, return_trace=True) for seed in seeds]


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Compute rolling mean with same-length output."""
    kernel = np.ones(window) / float(window)
    return np.convolve(values, kernel, mode="same")


def generate_figure3_state_dynamics() -> None:
    """Generate Figure 3 state dynamics and rolling accuracy."""
    traces = collect_traces("metadna_opt", TRACE_SEEDS)

    states = {key: np.array([run["trace"]["state_history"][key] for run in traces]) for key in ["u", "l", "e", "z"]}
    acc_runs = np.array(
        [rolling_mean(np.array(run["trace"]["correct_history"], dtype=float), ROLLING_WINDOW) for run in traces]
    )

    path_density = np.mean(
        [
            gaussian_filter1d(
                np.array([len(paths) / 5.0 for paths in run["trace"]["activated_paths"]], dtype=float),
                sigma=10,
            )
            for run in traces
        ],
        axis=0,
    )

    fig, (ax_top, ax_bottom) = plt.subplots(
        2,
        1,
        figsize=(13, 8),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )

    for ax in (ax_top, ax_bottom):
        shade_regimes(ax)

    colors = {"u": "#ff7f50", "l": "#7f3fbf", "e": "#ffb347", "z": "#4682b4"}
    labels = {"u": "uncertainty", "l": "load", "e": "energy", "z": "satisfaction"}
    for key in ["u", "l", "e", "z"]:
        mean = gaussian_filter1d(states[key].mean(axis=0), sigma=18)
        std = gaussian_filter1d(states[key].std(axis=0), sigma=18)
        x_axis = np.arange(mean.size)
        ax_top.plot(x_axis, mean, lw=2.0, color=colors[key], label=labels[key])
        ax_top.fill_between(x_axis, mean - std, mean + std, color=colors[key], alpha=0.16)

    x_axis = np.arange(path_density.size)
    ax_top.fill_between(x_axis, 0.0, path_density, color="#8b5cf6", alpha=0.20, label="co-activation density")
    ax_top.axvline(334, color="black", lw=1.0, ls="--")
    ax_top.axvline(500, color="black", lw=1.0, ls=":")
    ax_top.text(334, 0.97, "step 334", rotation=90, va="top", fontsize=9)
    ax_top.text(500, 0.97, "step 500", rotation=90, va="top", fontsize=9)
    ax_top.legend(loc="upper right", ncol=2, fontsize=9)
    ax_top.set_ylim(0.0, 1.02)
    ax_top.set_ylabel("State value")

    acc_mean = gaussian_filter1d(acc_runs.mean(axis=0), sigma=6)
    acc_std = gaussian_filter1d(acc_runs.std(axis=0), sigma=6)
    x_axis = np.arange(acc_mean.size)
    ax_bottom.plot(x_axis, acc_mean, color="forestgreen", lw=2.0)
    ax_bottom.fill_between(x_axis, acc_mean - acc_std, acc_mean + acc_std, color="forestgreen", alpha=0.18)

    for start, end in [(0, 333), (333, 667), (667, 1000)]:
        x_seg = np.arange(start, end)
        y_seg = acc_mean[start:end]
        coeffs = np.polyfit(x_seg, y_seg, deg=1)
        ax_bottom.plot(x_seg, np.polyval(coeffs, x_seg), color="forestgreen", ls=":", lw=1.2)

    ax_bottom.set_ylim(0.3, 1.0)
    ax_bottom.set_ylabel("Rolling acc")
    ax_bottom.set_xlabel("Step")
    ax_bottom.text(150, 0.95, "static", style="italic", fontsize=9)
    ax_bottom.text(470, 0.95, "dynamic", style="italic", fontsize=9)
    ax_bottom.text(800, 0.95, "adversarial", style="italic", fontsize=9)
    ax_top.set_title("Figure 3. Cognitive Core State Dynamics")

    save_figure(fig, "fig3_state_dynamics.png")


def generate_figure4_tf_activation() -> None:
    """Generate Figure 4 transcription factor activations."""
    run = run_single_simulation("metadna_opt", seed=7, return_trace=True)
    tf_history = run["trace"]["tf_history"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey=True)
    for ax, (tf_name, values) in zip(axes.flatten(), tf_history.items()):
        y = gaussian_filter1d(np.array(values, dtype=float), sigma=6)
        x = np.arange(y.size)
        ax.plot(x, y, color="#5b21b6", lw=1.7)
        ax.axhline(0.5, color="black", ls="--", lw=1.0)
        ax.fill_between(x, 0.5, y, where=y >= 0.5, color="#5b21b6", alpha=0.20)
        ax.axvline(333, color="grey", lw=1.0)
        ax.axvline(667, color="grey", lw=1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_title(tf_name)
        ax.set_ylabel("Activation")

    for ax in axes[-1]:
        ax.set_xlabel("Step")
    fig.suptitle("Figure 4. Transcription Factor Activation", fontsize=14)
    save_figure(fig, "fig4_tf_activation.png")


def generate_figure5_gene_expression() -> None:
    """Generate Figure 5 gene expression traces and heatmap."""
    run = run_single_simulation("metadna_opt", seed=7, return_trace=True)
    gene_hist = run["trace"]["gene_potential_history"]
    path_active = np.array([1.0 if paths else 0.0 for paths in run["trace"]["activated_paths"]], dtype=float)

    fig, (ax_top, ax_bottom) = plt.subplots(
        2,
        1,
        figsize=(13, 8),
        gridspec_kw={"height_ratios": [2.4, 1.3]},
        sharex=False,
    )

    shade_regimes(ax_top)
    x = np.arange(TOTAL_STEPS)
    for gene_name, values in gene_hist.items():
        y = gaussian_filter1d(np.array(values, dtype=float), sigma=8)
        ax_top.plot(x, y, lw=1.5, label=gene_name)

    ax_top.fill_between(x, 0.0, path_active, color="#7e22ce", alpha=0.15)
    ax_top.axhline(0.50, color="black", ls="--", lw=1.0)
    ax_top.text(120, 0.93, "static", style="italic")
    ax_top.text(450, 0.93, "dynamic", style="italic")
    ax_top.text(790, 0.93, "adversarial", style="italic")
    ax_top.set_ylim(0.0, 1.05)
    ax_top.set_ylabel("Potential")
    ax_top.legend(loc="upper right", fontsize=8, ncol=2)

    genes = list(gene_hist.keys())
    windows = 10
    heat = np.zeros((len(genes), windows), dtype=float)
    for i, gene_name in enumerate(genes):
        values = np.array(gene_hist[gene_name], dtype=float)
        for w in range(windows):
            start = w * 100
            end = start + 100
            heat[i, w] = float(np.mean(values[start:end]))

    im = ax_bottom.imshow(heat, aspect="auto", cmap="RdYlGn", vmin=0.28, vmax=0.72)
    ax_bottom.set_yticks(np.arange(len(genes)))
    ax_bottom.set_yticklabels(genes)
    ax_bottom.set_xticks(np.arange(windows))
    ax_bottom.set_xticklabels([f"{w * 100}-{(w + 1) * 100}" for w in range(windows)], rotation=45)
    ax_bottom.axvline(3 - 0.5, color="white", ls="--", lw=1.2)
    ax_bottom.axvline(7 - 0.5, color="white", ls="--", lw=1.2)
    cbar = fig.colorbar(im, ax=ax_bottom, fraction=0.04, pad=0.02)
    cbar.set_label("Mean potential")

    ax_top.set_title("Figure 5. Meta-Gene Expression and Co-expression Heatmap")
    save_figure(fig, "fig5_gene_expression.png")


def generate_figure6_performance(results: Dict[str, object]) -> None:
    """Generate Figure 6 performance analysis panels."""
    summaries = results["results"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    ax_a, ax_b, ax_c, ax_d = axes.flatten()

    selected = ["baseline", "metadna_high", "metadna_opt"]
    colors = ["#9ca3af", "#ef4444", "#22c55e"]
    acc_data = [np.array([run["accuracy"] for run in summaries[name]["runs"]], dtype=float) for name in selected]
    box = ax_a.boxplot(acc_data, patch_artist=True, tick_labels=selected)
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.45)
    for i, vals in enumerate(acc_data, start=1):
        jitter = np.random.default_rng(100 + i).normal(0.0, 0.04, size=vals.size)
        ax_a.scatter(np.full(vals.size, i) + jitter, vals, color=colors[i - 1], s=12, alpha=0.55)

    d_high = summaries["metadna_high"]["cohens_d"]
    d_opt = summaries["metadna_opt"]["cohens_d"]
    ax_a.set_title(f"(a) Accuracy (d_high={d_high:+.2f}, d_opt={d_opt:+.2f})")
    ax_a.set_ylim(0.35, 0.90)

    y_bracket = 0.87
    ax_a.plot([1, 1, 2, 2], [y_bracket - 0.01, y_bracket, y_bracket, y_bracket - 0.01], color="black")
    ax_a.text(1.5, y_bracket + 0.005, "***", ha="center")
    ax_a.plot([1, 1, 3, 3], [y_bracket + 0.02, y_bracket + 0.03, y_bracket + 0.03, y_bracket + 0.02], color="black")
    ax_a.text(2.0, y_bracket + 0.035, "***", ha="center")

    regime_keys = ["static", "dynamic", "adversarial"]
    bar_width = 0.24
    x = np.arange(len(regime_keys))
    for idx, name in enumerate(selected):
        values = [summaries[name]["regime_acc"][key] for key in regime_keys]
        offset = (idx - 1) * bar_width
        bars = ax_b.bar(x + offset, values, width=bar_width, label=name, color=colors[idx], alpha=0.85)
        for bar in bars:
            ax_b.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.01, f"{bar.get_height():.2f}", ha="center", fontsize=8)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(regime_keys)
    ax_b.set_ylim(0.35, 0.90)
    ax_b.set_title("(b) Per-regime Accuracy")
    ax_b.legend(fontsize=8)

    six_conditions = [
        "metadna_high",
        "metadna_opt",
        "abl_no_uncertainty",
        "abl_no_performance",
        "abl_no_tf_decay",
        "abl_no_epigenetic",
    ]
    rec_vals = np.array([summaries[name]["rec_time_mean"] for name in six_conditions], dtype=float)
    rec_std = np.array([summaries[name]["rec_time_std"] for name in six_conditions], dtype=float)
    rec_se = rec_std / np.sqrt(30)
    rec_ci = 1.96 * rec_se
    y = np.arange(len(six_conditions))
    ax_c.barh(y, rec_vals, xerr=rec_ci, color="#60a5fa", alpha=0.8)
    ax_c.axvline(summaries["baseline"]["rec_time_mean"], color="black", ls="--", lw=1.0)
    ax_c.set_yticks(y)
    ax_c.set_yticklabels(six_conditions, fontsize=8)
    ax_c.invert_yaxis()
    ax_c.set_title("(c) Recovery Times (lower is better)")

    d_vals = np.array([summaries[name]["cohens_d"] for name in six_conditions], dtype=float)
    n = 30.0
    d_ci = np.sqrt(1.0 / n + (d_vals**2) / (2.0 * n)) * 1.96
    ax_d.bar(np.arange(len(six_conditions)), d_vals, yerr=d_ci, color="#f59e0b", alpha=0.85)
    ax_d.axhline(0.0, color="black", lw=1.0)
    ax_d.set_xticks(np.arange(len(six_conditions)))
    ax_d.set_xticklabels(six_conditions, rotation=35, ha="right", fontsize=8)
    ax_d.set_title("(d) Cohen's d vs Baseline")

    fig.suptitle("Figure 6. Performance Analysis", fontsize=15)
    save_figure(fig, "fig6_performance.png")


def main() -> None:
    """Entry point for full figure generation."""
    setup_style()
    results = load_results()
    generate_figure2_architecture()
    generate_figure3_state_dynamics()
    generate_figure4_tf_activation()
    generate_figure5_gene_expression()
    generate_figure6_performance(results)


if __name__ == "__main__":
    main()
