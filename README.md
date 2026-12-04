# Quantitative elliptic billiard rigidity

An ongoing mathematical research and reproducibility project on how a single specular reflection at 45° constrains the shape and focal geometry of a planar convex billiard table. The [working manuscript](paper/main.pdf) uses support functions to connect the focal reflection defect to Hausdorff distance from confocal ellipses.

## Odd-branch stability update

The manuscript isolates the local stability threshold in (3.756606721304, 3.756606721305). At the threshold, balanced perturbations give both signs of variation. The even candidate remains higher immediately above the threshold until the later height crossing. Global optimality over unrestricted configurations remains open. See the [verification instructions](verification/README.md#odd-branch-stability-and-the-critical-quartic).

## Status of the results

| Status | Scope |
| --- | --- |
| Analytic proofs in the working draft | The reflection identity, blind focus recovery and focal stability (Theorem 1.1), sharp confocal Hausdorff stability (1.2), the zero-focal-distance finite-budget formula and the subcritical construction (1.3(1–2)), and the two-arc projection estimate (Lemma 4.2). An earlier AI-assisted audit checked portions of these arguments against a prior manuscript. |
| Reproduced computational certificate | At `(r,f,Delta) = (1,sqrt(3),1/5)`, the rational interval program reproduced the enclosure `0.0533454 < D_opt < 0.0533819`. Its mathematical reduction and interval implementation remain open to independent review. |
| Arguments pending review | The near-circle exact supremum (Theorem 4.3) and free-ellipse fitting (Theorem 1.4). The near-circle hypotheses do not cover the certified example. |
| Exploratory computations | The comparison of even and odd fitting expressions near `f/r = 3.758` and a sampled distance to a particular fitted ellipse at `f/r = 50`. |
| Open conjectures | Equality in the remaining subcritical regime and the exact small-defect constant for arbitrary rotated centered ellipses. |

The [proof-status record](proofs/STATUS.md) gives the evidence and remaining review questions for each claim. To report a discrepancy, include the manuscript version, theorem or script, parameters, and the calculation or argument that produced it.

## Repository contents

- [paper/](paper/) contains the working PDF, LaTeX source, figures and the bibliography embedded in the source.
- [verification/](verification/) contains the original verification programs and reproduction commands.
- [experiments/](experiments/) contains the figure generator and [run record](experiments/RESULTS.md).
- [history/](history/) documents the research history and the scope of the earlier audit.
- [CHANGELOG.md](CHANGELOG.md) records corrections and changes in claim status.

## Reproduce

Use Python with the versions in [requirements.txt](requirements.txt). Run these commands without Python's optimization flag because the original verifiers use assertions.

```sh
python -m pip install -r requirements.txt
python verification/verify_all.py
python verification/verify_off_axis.py
```

To regenerate the figures and compile the manuscript, use a working LaTeX installation with AMS classes and packages, graphics, hyperlinks and booktabs. Run from the repository root.

```sh
cd paper
python ../experiments/make_figures.py
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

## AI use and licensing

The research history records GPT and Gemini participation in exploration, numerical work and drafting. An earlier AI agent produced the archived audit. Codex helped prepare this review copy, rerun the bundled scripts and document limits of the evidence. AI contributions and successful checks are recorded so that readers can independently inspect the reasoning and implementation.

Proposed licenses for owner approval are MIT for original code and CC BY 4.0 for original manuscript, notes and figures. Historical and third-party material needs a rights review before inclusion. The proposal grants no license.
