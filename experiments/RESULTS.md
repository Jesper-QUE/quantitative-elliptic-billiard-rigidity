# Reproduction record

The original Work scripts were run on November 29, 2026 with Python 3.14.6 and NumPy 2.5.3. Figures were regenerated with Matplotlib 3.11.2.

| Run | Observed result |
| --- | --- |
| `python verification/verify_all.py` | Exit 0. All five assertion groups passed. The rational comparison displayed bounds of 0.0533454783 and 0.0533818001. The public claim uses the outward-rounded 0.0533454 and 0.0533819. |
| `python verification/verify_off_axis.py` | Exit 0. Displayed outside-neighborhood upper 0.0533374161 and axial lower 0.0533454783. The comparison applies to that exterior region. |
| Earlier audit script `f14b.py` from the private Work archive | Exit 0. At f/r = 3.758, the expressions evaluated to approximately 0.0850141661 and 0.0850141659. Its floating-point search reported a crossing near 3.75812584. |
| Section 5 of `verify_all.py` | The 30,000-point grids reported a crossing near 3.758016. At f/r = 50 the sampled candidate distance ratio was 0.00963851 and the sampled even expression was 0.00961521. |

The two floating-point crossing estimates use different optimizers. Figure 1 and Table 1 are exploratory. No interval certificate was run for either the fitting threshold or Theorem 4.3.

The public reproduction commands are in the repository README.
