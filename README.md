# Meta-DNA CSR Simulation Repository

Publication-quality, reproducible implementation of the Meta-DNA cognitive architecture from *Meta-DNA: A Cognitive Architecture for Structured Metacognitive Control* (Caro Piñeres et al., CSR 2025).

## Citation

```bibtex
@article{caropineres2025metadna,
  title   = {Meta-DNA: A Cognitive Architecture for Structured Metacognitive Control},
  author  = {Caro Piñeres, Manuel and Núñez Bertel, Yirlis Paola},
  journal = {Cognitive Systems Research},
  year    = {2025},
  note    = {CSR publication details as reported in manuscript}
}
```

## Quick Start

```bash
git clone https://github.com/loshigos/meta-dna.git
pip install -r requirements.txt
python src/metadna_simulation.py
```

## Repository Structure

| Path | Description |
| --- | --- |
| `README.md` | Project documentation and usage guide |
| `requirements.txt` | Pinned Python dependencies (Python 3.12) |
| `LICENSE` | MIT license |
| `src/init.py` | Source package marker |
| `src/metadna_simulation.py` | Core simulation, experimental runs, metrics export |
| `src/generate_figures.py` | Figure generation for Figures 2–6 |
| `data/simulation_results.json` | Simulation summary and run-level metrics |
| `figures/.gitkeep` | Keeps figure output directory in git |
| `tests/init.py` | Tests package marker |
| `tests/test_simulation.py` | Pytest-based simulation unit tests |

## Expected Output

Running `python src/metadna_simulation.py` prints the summary table for all 7 conditions with metrics corresponding to the Section 3 numerical validation targets in the issue prompt (accuracy, recovery time, cognitive efficiency, Cohen's *d*, Welch p-values).

## Regenerate Figures

```bash
python src/generate_figures.py
```

Generated outputs:
- `figures/fig2_architecture.png`
- `figures/fig3_state_dynamics.png`
- `figures/fig4_tf_activation.png`
- `figures/fig5_gene_expression.png`
- `figures/fig6_performance.png`

## Run Tests

```bash
pytest tests/
```

## License

This project is released under the MIT License.

## Authors

- Manuel Caro Piñeres — Conceptualization, Methodology
- Yirlis Paola Núñez Bertel — Investigation, Formal Analysis

## Acknowledgement

This work acknowledges support from the **Universidad de Córdoba Fortalecimiento de Grupos** grant.

## Validation checklist

Run these commands to verify the repository is complete and correct:

```bash
python -m pip install -r requirements.txt
python src/metadna_simulation.py
python src/generate_figures.py
pytest tests/
```
