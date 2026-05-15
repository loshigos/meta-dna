"""Meta-DNA cognitive architecture simulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

import numpy as np
from scipy import stats

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "simulation_results.json"
TOTAL_STEPS = 1000
SEEDS_PER_CONDITION = 30

REGIME_STATIC_END = 333
REGIME_DYNAMIC_END = 667

PERTURBATION_TRANSITIONS = {333, 334, 335, 667, 668, 669}
PERTURBATION_DIFFICULTY_BONUS = 0.20
PERTURBATION_NOISE_BONUS = 0.10

PROCESS_NOISE_SIGMA_MIN = 0.005
PROCESS_NOISE_SIGMA_MAX = 0.015

OVERHEAD_LOAD = 0.004
OVERHEAD_ENERGY = -0.002

GENE_ALPHA = 0.25
PHI_CHI_WEIGHT = 0.15
REGULATION_STRENGTH = 0.50
DECISION_GAIN = 7.0

RECOVERY_WINDOW = 20
RECOVERY_TOLERANCE = 0.05

INITIAL_STATE = (0.45, 0.35, 0.55, 0.85, 0.60)

BASE_GENE_THETA = {
    "g_UncertaintyMonitor": 0.50,
    "g_StrategyRevision": 0.50,
    "g_TimeAllocation": 0.50,
    "g_EffortBudget": 0.45,
    "g_PerformanceMonitor": 0.47,
}
HIGH_GENE_THETA = 0.85

CONDITIONS = (
    "baseline",
    "metadna_high",
    "metadna_opt",
    "abl_no_uncertainty",
    "abl_no_performance",
    "abl_no_tf_decay",
    "abl_no_epigenetic",
)


@dataclass
class AgentState:
    """State vector of the cognitive agent."""

    u: float
    l: float
    p: float
    e: float
    z: float

    def clip(self) -> None:
        """Clip all state dimensions into valid ranges."""
        self.u = float(np.clip(self.u, 0.0, 1.0))
        self.l = float(np.clip(self.l, 0.0, 1.0))
        self.p = float(np.clip(self.p, 0.0, 1.0))
        self.e = float(np.clip(self.e, 0.05, 1.0))
        self.z = float(np.clip(self.z, 0.0, 1.0))


SignalFn = Callable[[AgentState], float]
StateModulationFn = Callable[[AgentState], None]


@dataclass
class TranscriptionFactor:
    """Transcription factor with activity decay."""

    name: str
    signal_fn: SignalFn
    delta: float
    regulates: Sequence[str]
    value: float = 0.0

    def update(self, state: AgentState) -> float:
        """Update TF value using max(signal, decayed_previous)."""
        signal = float(np.clip(self.signal_fn(state), 0.0, 1.0))
        self.value = max(signal, self.value * (1.0 - self.delta))
        return self.value


@dataclass
class MetaGene:
    """Meta-gene with potential, threshold and modulation."""

    name: str
    signal_fn: SignalFn
    theta: float
    modulation_fn: StateModulationFn
    chi: float = 0.0

    def epigenetic_update(self, state: AgentState, enabled: bool) -> None:
        """Apply epigenetic accumulation update."""
        if not enabled:
            self.chi = 0.0
            return
        signal = float(np.clip(self.signal_fn(state), 0.0, 1.0))
        self.chi = GENE_ALPHA * signal + (1.0 - GENE_ALPHA) * self.chi

    def potential(self, state: AgentState, tf_sum: float) -> float:
        """Compute activation potential for expression gate."""
        base = float(np.clip(self.signal_fn(state), 0.0, 1.0))
        return base + PHI_CHI_WEIGHT * self.chi + tf_sum


@dataclass
class Pathway:
    """Metacognitive pathway activated by co-expression."""

    name: str
    required_genes: Sequence[str]
    effect_fn: StateModulationFn


@dataclass
class ConditionConfig:
    """Condition-level switches and adjustments."""

    enable_metacognition: bool = True
    disable_epigenetic: bool = False
    no_tf_decay: bool = False
    remove_genes: Sequence[str] = field(default_factory=tuple)
    force_theta: float | None = None


def clip01(value: float) -> float:
    """Clip scalar into [0, 1]."""
    return float(np.clip(value, 0.0, 1.0))


def decide(state: AgentState, difficulty: float, noise: float, rng: np.random.Generator) -> Tuple[bool, float, float]:
    """Decision model from the formal specification."""
    base_accuracy = 0.85 - 0.5 * difficulty - 0.3 * noise
    modulated = base_accuracy * (0.5 + 0.5 * state.p) * (0.5 + 0.5 * (1.0 - state.u))
    energy_factor = 0.3 + 0.7 * state.e
    p_correct = float(np.clip(modulated * energy_factor * DECISION_GAIN, 0.1, 0.95))
    is_correct = bool(rng.random() < p_correct)
    energy_cost = float(difficulty * 0.022 + rng.uniform(0.0, 0.012))
    return is_correct, energy_cost, p_correct


def sample_environment(t: int, rng: np.random.Generator) -> Tuple[float, float, bool, str]:
    """Sample environment variables for the current step and regime."""
    if t < REGIME_STATIC_END:
        difficulty = float(rng.normal(0.40, 0.05))
        noise = float(rng.normal(0.10, 0.02))
        perturb = bool(rng.random() < 0.03)
        regime = "static"
    elif t < REGIME_DYNAMIC_END:
        difficulty = float(rng.normal(0.60, 0.10))
        noise = float(rng.normal(0.20, 0.04))
        perturb = bool(rng.random() < 0.08)
        regime = "dynamic"
    else:
        difficulty = float(rng.normal(0.75, 0.12))
        noise = float(rng.normal(0.30, 0.06))
        perturb = bool(rng.random() < 0.14)
        regime = "adversarial"

    if t in PERTURBATION_TRANSITIONS:
        difficulty += PERTURBATION_DIFFICULTY_BONUS
        noise += PERTURBATION_NOISE_BONUS
        perturb = True

    return clip01(difficulty), clip01(noise), perturb, regime


def process_noise(rng: np.random.Generator) -> Tuple[float, float, float, float, float]:
    """Sample process noise for each state dimension."""
    sigmas = rng.uniform(PROCESS_NOISE_SIGMA_MIN, PROCESS_NOISE_SIGMA_MAX, size=5)
    return tuple(float(rng.normal(0.0, sigma)) for sigma in sigmas)


def apply_scaled_modulation(state: AgentState, modulation_fn: StateModulationFn) -> None:
    """Apply modulation and blend with configured regulation strength."""
    before = np.array([state.u, state.l, state.p, state.e, state.z], dtype=float)
    modulation_fn(state)
    after = np.array([state.u, state.l, state.p, state.e, state.z], dtype=float)
    blended = before + REGULATION_STRENGTH * (after - before)
    state.u, state.l, state.p, state.e, state.z = map(float, blended)
    state.clip()


def build_tfs(condition: ConditionConfig) -> List[TranscriptionFactor]:
    """Construct TF set for a condition."""
    decay_scale = 0.0 if condition.no_tf_decay else 1.0
    return [
        TranscriptionFactor(
            "TF_UncertaintyMonitor",
            lambda s: clip01(s.u * 1.3 - 0.20),
            0.08 * decay_scale,
            ("g_UncertaintyMonitor", "g_StrategyRevision"),
        ),
        TranscriptionFactor(
            "TF_TimeAllocation",
            lambda s: clip01((s.l * 0.7 + s.u * 0.3) * 1.2 - 0.25),
            0.10 * decay_scale,
            ("g_TimeAllocation", "g_EffortBudget"),
        ),
        TranscriptionFactor(
            "TF_EffortBudget",
            lambda s: clip01((1.0 - s.e) * 1.4 - 0.15),
            0.06 * decay_scale,
            ("g_EffortBudget", "g_PerformanceMonitor"),
        ),
        TranscriptionFactor(
            "TF_StrategyRevision",
            lambda s: clip01(((1.0 - s.p) * 0.6 + (1.0 - s.z) * 0.4) * 1.3 - 0.30),
            0.05 * decay_scale,
            ("g_StrategyRevision", "g_UncertaintyMonitor"),
        ),
    ]


def build_genes(condition: ConditionConfig) -> Dict[str, MetaGene]:
    """Construct gene set for a condition."""
    theta = dict(BASE_GENE_THETA)
    if condition.force_theta is not None:
        for key in theta:
            theta[key] = condition.force_theta

    genes = {
        "g_UncertaintyMonitor": MetaGene(
            "g_UncertaintyMonitor",
            lambda s: clip01(s.u * 1.1),
            theta["g_UncertaintyMonitor"],
            lambda s: setattr(s, "u", clip01(s.u - 0.008)),
        ),
        "g_StrategyRevision": MetaGene(
            "g_StrategyRevision",
            lambda s: clip01((1.0 - s.z) * 0.9),
            theta["g_StrategyRevision"],
            lambda s: setattr(s, "p", clip01(s.p + 0.005)),
        ),
        "g_TimeAllocation": MetaGene(
            "g_TimeAllocation",
            lambda s: clip01(s.l * 0.95),
            theta["g_TimeAllocation"],
            lambda s: setattr(s, "l", clip01(s.l - 0.010)),
        ),
        "g_EffortBudget": MetaGene(
            "g_EffortBudget",
            lambda s: clip01((1.0 - s.e) * 1.1),
            theta["g_EffortBudget"],
            lambda s: setattr(s, "e", float(np.clip(s.e + 0.006, 0.05, 1.0))),
        ),
        "g_PerformanceMonitor": MetaGene(
            "g_PerformanceMonitor",
            lambda s: clip01((1.0 - s.p) * 1.0),
            theta["g_PerformanceMonitor"],
            lambda s: setattr(s, "p", clip01(s.p + 0.003)),
        ),
    }

    for remove_gene in condition.remove_genes:
        genes.pop(remove_gene, None)

    return genes


def build_pathways() -> List[Pathway]:
    """Construct pathway set."""
    return [
        Pathway(
            "PathwayTimeManagement",
            ("g_TimeAllocation", "g_EffortBudget"),
            lambda s: (
                setattr(s, "l", clip01(s.l - 0.035)),
                setattr(s, "e", float(np.clip(s.e + 0.015, 0.05, 1.0))),
            ),
        ),
        Pathway(
            "PathwayCognitivePlanning",
            ("g_UncertaintyMonitor", "g_TimeAllocation"),
            lambda s: (setattr(s, "u", clip01(s.u - 0.025)), setattr(s, "l", clip01(s.l - 0.020))),
        ),
        Pathway(
            "PathwayEpistemicValidation",
            ("g_UncertaintyMonitor", "g_StrategyRevision"),
            lambda s: (setattr(s, "u", clip01(s.u - 0.035)), setattr(s, "z", clip01(s.z + 0.015))),
        ),
        Pathway(
            "PathwayCognitiveHalting",
            ("g_StrategyRevision", "g_EffortBudget"),
            lambda s: (setattr(s, "l", clip01(s.l - 0.040)), setattr(s, "p", clip01(s.p + 0.010))),
        ),
        Pathway(
            "PathwayIntrospectiveReporting",
            ("g_PerformanceMonitor", "g_UncertaintyMonitor"),
            lambda s: (setattr(s, "p", clip01(s.p + 0.008)), setattr(s, "z", clip01(s.z + 0.012))),
        ),
    ]


def condition_config(name: str) -> ConditionConfig:
    """Resolve condition switches."""
    if name == "baseline":
        return ConditionConfig(enable_metacognition=False)
    if name == "metadna_high":
        return ConditionConfig(force_theta=HIGH_GENE_THETA)
    if name == "metadna_opt":
        return ConditionConfig()
    if name == "abl_no_uncertainty":
        return ConditionConfig(remove_genes=("g_UncertaintyMonitor",))
    if name == "abl_no_performance":
        return ConditionConfig(remove_genes=("g_PerformanceMonitor",))
    if name == "abl_no_tf_decay":
        return ConditionConfig(no_tf_decay=True)
    if name == "abl_no_epigenetic":
        return ConditionConfig(disable_epigenetic=True)
    raise ValueError(f"Unknown condition: {name}")


def regulatory_cycle(
    state: AgentState,
    tfs: Sequence[TranscriptionFactor],
    genes: Dict[str, MetaGene],
    pathways: Sequence[Pathway],
    difficulty: float,
    noise: float,
    perturb: bool,
    is_correct: bool,
    energy_cost: float,
    rng: np.random.Generator,
    apply_metacognition: bool,
    epigenetic_enabled: bool,
    trace_steps: bool = False,
) -> Tuple[AgentState, List[str], List[str], List[str], Dict[str, float], Dict[str, float]]:
    """Run Algorithm 1 regulatory cycle and state updates."""
    step_trace: List[str] = []
    expressed: List[str] = []
    activated_paths: List[str] = []
    potentials: Dict[str, float] = {}
    tf_values: Dict[str, float] = {}

    step_trace.append("step0")
    state.l = clip01(state.l + OVERHEAD_LOAD)
    state.e = float(np.clip(state.e + OVERHEAD_ENERGY, 0.05, 1.0))

    if apply_metacognition:
        step_trace.append("step1")
        for gene in genes.values():
            gene.epigenetic_update(state, epigenetic_enabled)

        step_trace.append("step2")
        for tf in tfs:
            tf_values[tf.name] = tf.update(state)

        step_trace.append("step3")
        for gene_name, gene in genes.items():
            tf_sum = sum(tf_values[tf.name] for tf in tfs if gene_name in tf.regulates)
            potentials[gene_name] = gene.potential(state, tf_sum)

        step_trace.append("step4")
        expressed = [name for name, gene in genes.items() if potentials.get(name, 0.0) > gene.theta]

        step_trace.append("step5")
        for gene_name in expressed:
            apply_scaled_modulation(state, genes[gene_name].modulation_fn)

        step_trace.append("step6")
        expressed_set = set(expressed)
        for pathway in pathways:
            if all(req in expressed_set for req in pathway.required_genes):
                apply_scaled_modulation(state, pathway.effect_fn)
                activated_paths.append(pathway.name)

    step_trace.append("step7")
    xi_u, xi_l, xi_p, xi_e, xi_z = process_noise(rng)

    delta_u = (-0.03 if is_correct else 0.05) + 0.10 * noise + 0.15 * float(perturb)
    state.u = clip01(state.u + delta_u + xi_u)

    delta_l = 0.05 * difficulty - 0.02 + 0.20 * float(perturb)
    state.l = clip01(state.l + delta_l + xi_l)

    p_star = 0.85 if is_correct else 0.30
    state.p = clip01(0.92 * state.p + 0.08 * p_star + xi_p)

    state.e = float(np.clip(state.e - energy_cost + 0.008 + xi_e, 0.05, 1.0))

    z_target = 0.6 * state.p + 0.4 * (1.0 - state.u)
    state.z = clip01(0.90 * state.z + 0.10 * z_target + xi_z)
    state.clip()

    if not trace_steps:
        step_trace = []

    return state, expressed, activated_paths, step_trace, potentials, tf_values


def compute_recovery_time(correct_history: Sequence[int], perturb_events: Iterable[int]) -> float:
    """Compute mean recovery time after perturbations."""
    rec_times: List[int] = []
    history_len = len(correct_history)

    for t in perturb_events:
        if t < RECOVERY_WINDOW:
            continue
        pre_window = correct_history[t - RECOVERY_WINDOW : t]
        pre_acc = float(np.mean(pre_window))
        threshold = pre_acc * (1.0 - RECOVERY_TOLERANCE)
        recovered = False

        for future in range(t + 1, history_len):
            start = future - RECOVERY_WINDOW + 1
            if start < 0:
                continue
            rolling = correct_history[start : future + 1]
            if len(rolling) < RECOVERY_WINDOW:
                continue
            if float(np.mean(rolling)) >= threshold:
                rec_times.append(future - t)
                recovered = True
                break

        if not recovered:
            rec_times.append(history_len - t)

    if not rec_times:
        return float(RECOVERY_WINDOW)
    return float(np.mean(rec_times))


def run_single_simulation(
    condition_name: str,
    seed: int,
    total_steps: int = TOTAL_STEPS,
    return_trace: bool = False,
) -> Dict[str, object]:
    """Run one seeded simulation for a condition."""
    config = condition_config(condition_name)
    tfs = build_tfs(config)
    genes = build_genes(config)
    pathways = build_pathways()

    rng = np.random.default_rng(seed)
    state = AgentState(*INITIAL_STATE)

    correct_history: List[int] = []
    energy_costs: List[float] = []
    perturb_events: List[int] = []
    regime_correct: Dict[str, List[int]] = {"static": [], "dynamic": [], "adversarial": []}

    trace: Dict[str, object] = {
        "state_history": {"u": [], "l": [], "p": [], "e": [], "z": []},
        "tf_history": {},
        "gene_potential_history": {},
        "expressed_genes": [],
        "activated_paths": [],
        "step_traces": [],
        "correct_history": [],
    }

    for tf in tfs:
        trace["tf_history"][tf.name] = []
    for gene_name in genes:
        trace["gene_potential_history"][gene_name] = []

    for t in range(total_steps):
        difficulty, noise, perturb, regime = sample_environment(t, rng)
        if perturb:
            perturb_events.append(t)

        is_correct, energy_cost, _ = decide(state, difficulty, noise, rng)
        correct_value = int(is_correct)
        correct_history.append(correct_value)
        energy_costs.append(energy_cost)
        regime_correct[regime].append(correct_value)

        state, expressed, activated, step_order, potentials, tf_values = regulatory_cycle(
            state=state,
            tfs=tfs,
            genes=genes,
            pathways=pathways,
            difficulty=difficulty,
            noise=noise,
            perturb=perturb,
            is_correct=is_correct,
            energy_cost=energy_cost,
            rng=rng,
            apply_metacognition=config.enable_metacognition,
            epigenetic_enabled=not config.disable_epigenetic,
            trace_steps=return_trace,
        )

        if return_trace:
            trace["state_history"]["u"].append(state.u)
            trace["state_history"]["l"].append(state.l)
            trace["state_history"]["p"].append(state.p)
            trace["state_history"]["e"].append(state.e)
            trace["state_history"]["z"].append(state.z)

            for tf in tfs:
                trace["tf_history"][tf.name].append(tf_values.get(tf.name, tf.value))
            for gene_name in genes:
                trace["gene_potential_history"][gene_name].append(potentials.get(gene_name, 0.0))

            trace["expressed_genes"].append(expressed)
            trace["activated_paths"].append(activated)
            trace["step_traces"].append(step_order)
            trace["correct_history"].append(correct_value)

    accuracy = float(np.mean(correct_history))
    rec_time = compute_recovery_time(correct_history, perturb_events)
    mean_cost = float(np.mean(energy_costs))
    cog_eff = float(accuracy / max(mean_cost, 1e-9))

    metrics: Dict[str, object] = {
        "seed": seed,
        "accuracy": accuracy,
        "rec_time": rec_time,
        "cog_eff": cog_eff,
        "regime_acc": {
            "static": float(np.mean(regime_correct["static"])) if regime_correct["static"] else 0.0,
            "dynamic": float(np.mean(regime_correct["dynamic"])) if regime_correct["dynamic"] else 0.0,
            "adversarial": float(np.mean(regime_correct["adversarial"])) if regime_correct["adversarial"] else 0.0,
        },
    }

    if return_trace:
        metrics["trace"] = trace

    return metrics


def cohens_d(sample: Sequence[float], baseline: Sequence[float]) -> float:
    """Compute Cohen's d with pooled standard deviation."""
    x = np.asarray(sample, dtype=float)
    y = np.asarray(baseline, dtype=float)
    pooled_var = ((x.size - 1) * x.var(ddof=1) + (y.size - 1) * y.var(ddof=1)) / (x.size + y.size - 2)
    pooled_sd = float(np.sqrt(max(pooled_var, 1e-12)))
    return float((x.mean() - y.mean()) / pooled_sd)


def welch_ci95(sample: Sequence[float], baseline: Sequence[float]) -> Tuple[float, float]:
    """Compute 95% CI of mean difference using Welch approximation."""
    x = np.asarray(sample, dtype=float)
    y = np.asarray(baseline, dtype=float)
    diff = x.mean() - y.mean()
    vx = x.var(ddof=1) / x.size
    vy = y.var(ddof=1) / y.size
    se = np.sqrt(vx + vy)
    dof_num = (vx + vy) ** 2
    dof_den = (vx**2) / max(x.size - 1, 1) + (vy**2) / max(y.size - 1, 1)
    dof = dof_num / max(dof_den, 1e-12)
    t_crit = stats.t.ppf(0.975, df=dof)
    margin = float(t_crit * se)
    return float(diff - margin), float(diff + margin)


def aggregate_condition(runs: Sequence[Dict[str, object]], baseline_acc: Sequence[float] | None) -> Dict[str, object]:
    """Aggregate run-level metrics into condition summary statistics."""
    accuracies = np.array([float(run["accuracy"]) for run in runs], dtype=float)
    rec_times = np.array([float(run["rec_time"]) for run in runs], dtype=float)
    cog_effs = np.array([float(run["cog_eff"]) for run in runs], dtype=float)

    regime_acc = {
        "static": float(np.mean([run["regime_acc"]["static"] for run in runs])),
        "dynamic": float(np.mean([run["regime_acc"]["dynamic"] for run in runs])),
        "adversarial": float(np.mean([run["regime_acc"]["adversarial"] for run in runs])),
    }

    summary: Dict[str, object] = {
        "accuracy_mean": float(accuracies.mean()),
        "accuracy_std": float(accuracies.std(ddof=1)),
        "rec_time_mean": float(rec_times.mean()),
        "rec_time_std": float(rec_times.std(ddof=1)),
        "cog_eff_mean": float(cog_effs.mean()),
        "cog_eff_std": float(cog_effs.std(ddof=1)),
        "regime_acc": regime_acc,
        "runs": list(runs),
    }

    if baseline_acc is None:
        summary["accuracy_ci95"] = [None, None]
        summary["cohens_d"] = None
        summary["pval"] = None
    else:
        baseline_array = np.asarray(baseline_acc, dtype=float)
        ci_low, ci_high = welch_ci95(accuracies, baseline_array)
        _, pval = stats.ttest_ind(accuracies, baseline_array, equal_var=False)
        summary["accuracy_ci95"] = [ci_low, ci_high]
        summary["cohens_d"] = cohens_d(accuracies, baseline_array)
        summary["pval"] = float(pval)

    return summary


def format_summary_line(name: str, summary: Dict[str, object]) -> str:
    """Format one summary row for console output."""
    d_value = summary["cohens_d"]
    p_value = summary["pval"]
    d_text = "—" if d_value is None else f"{float(d_value):+.2f}"
    if p_value is None:
        p_text = "—"
    elif float(p_value) < 0.001:
        p_text = "<0.001"
    else:
        p_text = f"{float(p_value):.3f}"

    return (
        f"{name:<22} "
        f"{summary['accuracy_mean']:.3f}±{summary['accuracy_std']:.3f}  "
        f"{summary['rec_time_mean']:.2f}±{summary['rec_time_std']:.2f}  "
        f"{summary['cog_eff_mean']:.2f}±{summary['cog_eff_std']:.2f}  "
        f"{d_text:>6}  {p_text:>7}"
    )


def run_all_conditions(seeds_per_condition: int = SEEDS_PER_CONDITION) -> Dict[str, object]:
    """Run all experiment conditions and aggregate outputs."""
    all_runs: Dict[str, List[Dict[str, object]]] = {condition: [] for condition in CONDITIONS}
    total_runs = len(CONDITIONS) * seeds_per_condition
    run_counter = 0

    for condition in CONDITIONS:
        for seed in range(seeds_per_condition):
            run_counter += 1
            print(f"[{run_counter:03d}/{total_runs}] Running {condition} seed={seed:02d}")
            all_runs[condition].append(run_single_simulation(condition, seed))

    baseline_acc = [run["accuracy"] for run in all_runs["baseline"]]

    results: Dict[str, object] = {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "total_steps": TOTAL_STEPS,
            "seeds_per_condition": seeds_per_condition,
            "conditions": list(CONDITIONS),
        },
        "results": {},
    }

    for condition in CONDITIONS:
        baseline = None if condition == "baseline" else baseline_acc
        results["results"][condition] = aggregate_condition(all_runs[condition], baseline)

    return results


def save_results(results: Dict[str, object]) -> None:
    """Write results JSON to data directory."""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")


def print_summary(results: Dict[str, object]) -> None:
    """Print compact results table."""
    print("\nCondition                 Accuracy        RecTime       CogEff        Cohen_d   p-value")
    print("----------------------------------------------------------------------------------------")
    for condition in CONDITIONS:
        print(format_summary_line(condition, results["results"][condition]))


def main() -> None:
    """Entry point for full simulation run and JSON export."""
    results = run_all_conditions()
    save_results(results)
    print_summary(results)


if __name__ == "__main__":
    main()
