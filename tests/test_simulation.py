"""Tests for Meta-DNA simulation behavior."""

from __future__ import annotations

import numpy as np

from src.metadna_simulation import (
    AgentState,
    build_genes,
    build_pathways,
    build_tfs,
    condition_config,
    regulatory_cycle,
    run_single_simulation,
)


def test_state_bounds() -> None:
    """All state values stay in [0,1] after full run."""
    result = run_single_simulation("metadna_opt", seed=7, return_trace=True)
    states = result["trace"]["state_history"]
    for key in ("u", "l", "p", "e", "z"):
        values = np.asarray(states[key], dtype=float)
        assert np.all(values >= 0.0)
        assert np.all(values <= 1.0)


def test_regulatory_cycle_steps() -> None:
    """Algorithm 1 step sequence is respected."""
    state = AgentState(0.7, 0.5, 0.4, 0.3, 0.5)
    cfg = condition_config("metadna_opt")
    tfs = build_tfs(cfg)
    genes = build_genes(cfg)
    pathways = build_pathways()
    rng = np.random.default_rng(12)

    _, _, _, step_trace, _, _ = regulatory_cycle(
        state=state,
        tfs=tfs,
        genes=genes,
        pathways=pathways,
        difficulty=0.7,
        noise=0.2,
        perturb=True,
        is_correct=False,
        energy_cost=0.02,
        rng=rng,
        apply_metacognition=True,
        epigenetic_enabled=True,
        trace_steps=True,
    )

    assert step_trace == ["step0", "step1", "step2", "step3", "step4", "step5", "step6", "step7"]


def test_gene_threshold() -> None:
    """EffortBudget activates before UncertaintyMonitor in depleted/high-certainty states."""
    genes = build_genes(condition_config("metadna_opt"))
    state = AgentState(u=0.05, l=0.2, p=0.6, e=0.1, z=0.6)

    effort_potential = genes["g_EffortBudget"].potential(state, tf_sum=0.6)
    unc_potential = genes["g_UncertaintyMonitor"].potential(state, tf_sum=0.0)

    assert effort_potential > genes["g_EffortBudget"].theta
    assert unc_potential <= genes["g_UncertaintyMonitor"].theta


def test_pathway_coexpression() -> None:
    """EpistemicValidation requires both g_UncertaintyMonitor and g_StrategyRevision."""
    pathways = build_pathways()
    target = next(path for path in pathways if path.name == "PathwayEpistemicValidation")
    assert all(g in {"g_UncertaintyMonitor", "g_StrategyRevision"} for g in target.required_genes)
    assert set(target.required_genes) == {"g_UncertaintyMonitor", "g_StrategyRevision"}


def test_epigenetic_accumulation() -> None:
    """Epigenetic state accumulates monotonically with repeated high signal."""
    genes = build_genes(condition_config("metadna_opt"))
    gene = genes["g_EffortBudget"]
    state = AgentState(u=0.2, l=0.4, p=0.6, e=0.05, z=0.5)

    values = []
    for _ in range(8):
        gene.epigenetic_update(state, enabled=True)
        values.append(gene.chi)

    assert all(b >= a for a, b in zip(values, values[1:]))


def test_tf_decay() -> None:
    """TF decay with delta=0.08 halves around 8-9 steps."""
    tf = build_tfs(condition_config("metadna_opt"))[0]
    high_state = AgentState(u=1.0, l=0.2, p=0.8, e=0.8, z=0.8)
    low_state = AgentState(u=0.0, l=0.2, p=0.8, e=0.8, z=0.8)

    tf.update(high_state)
    initial = tf.value
    for _ in range(9):
        tf.update(low_state)

    assert tf.value <= initial * 0.55
    assert tf.value >= initial * 0.40


def test_ablation_no_metacog() -> None:
    """Baseline accuracy remains near expected range."""
    accuracies = [run_single_simulation("baseline", seed=i)["accuracy"] for i in range(30)]
    mean_accuracy = float(np.mean(accuracies))
    assert abs(mean_accuracy - 0.575) <= 0.05


def test_cohens_d_direction() -> None:
    """metadna_opt outperforms baseline on average."""
    baseline_acc = [run_single_simulation("baseline", seed=i)["accuracy"] for i in range(30)]
    opt_acc = [run_single_simulation("metadna_opt", seed=i)["accuracy"] for i in range(30)]
    assert float(np.mean(opt_acc)) > float(np.mean(baseline_acc))
