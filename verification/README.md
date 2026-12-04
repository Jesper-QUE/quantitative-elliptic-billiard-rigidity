# Verification programs

Run from the repository root with the environment in the main README. The programs are preserved as received, including their original output wording.

| Program | Scope |
| --- | --- |
| `verify_all.py`, sections 1–3 | Floating-point checks of identities, confocal sharpness examples and the zero-focal-distance formula. |
| `verify_all.py`, section 4 | Rational interval enclosure for `(1,sqrt(3),1/5)`. The interval work uses rational or scaled integer bounds and integer square roots. Final display converts bounds to decimal. |
| `verify_all.py`, section 5 | Floating-point grid and fitted-ellipse diagnostics. See the proof-status record for the limits of the output labeled “OK.” |
| `verify_off_axis.py` | Rational comparison for the same example, skipping cells wholly within the neighborhood given by v < 0.1 and \|u − π/2\| < 0.02 in the script's angular coordinates. |

The programs use assertions. Run without `-O` or `PYTHONOPTIMIZE`.

Run `python verification/verify_mixed_grid.py` with NumPy and assertions enabled. At x = 3.75813 the shifted-grid certificate gives 0.08501217 < L(x) < 0.0875 for the unrestricted linearized problem.

Run `node verification/verify_valley.js` (Node.js 24, no dependencies) for the local exclusion near a = 0.264. From verification/, the rational witness check is `python -c "from verify_f50 import F,odd; print(odd(F('3.75812584'),F('.21713694'),F('.08501224237')))"`.
Run from the repository root:
    node verification/verify_valley.js --geometry --odd-slope --even-strip --continue-endpoints
    python verification/verify_endpoint_order.py

## Odd-branch stability and the critical quartic

From the repository root, run both commands with assertions enabled. The first verifies the stability switch and compares stationary heights. The second refines its location and certifies opposite signs of the quartic residual along two balanced perturbations.

```sh
python verification/verify_odd_stability_switch.py
python verification/verify_critical_quartic.py
```
