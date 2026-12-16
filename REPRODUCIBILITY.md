# Reproducibility

The verified public source snapshot preserves relative imports and frozen policies; model/data resources are excluded. There are four distinct levels:

1. Rebuild figures/tables from included full-precision aggregate/chart data. Install publication requirements separately; Graphviz DOT and SVG remain editable. Run the plotting scripts from the repository root with pandas, NumPy, Matplotlib, Pillow and Graphviz installed. Configure Graphviz on PATH. The script path wp5_1_2/source/visualization-scripts/ contains the original plot logic and later readability refinements.
2. Compile the already expanded portable LaTeX from each document's own directory with Tectonic, e.g. `Set-Location wp5_1_2/report; tectonic Truth_Guardian_Scientific_Report.tex`. Original accepted PDFs are preserved. Word is editable and equations are native OMML. System Times New Roman/Arial are required for rebuilding; font binaries are not included.
3. Replay saved prediction metrics/bootstrap using extract_evidence.py, augment_evidence.py, verify_all_metric_columns.py and replay_statistics.py only with authorized original research inputs. Those inputs are deliberately absent. Existing verification records establish 53 rows/1,431 metric cells and six ×2,000 source-cluster comparisons; they are not a claim that the archive contains raw predictions for a public replay.
4. Perform inference after exact artifact import and isolated dependency preparation. Reproduce historical training only from the original lawful data/checkpoints/configuration, with hardware nondeterminism caveats. This release performs no training.

Lightweight checks:
```powershell
python -I scripts/validate_repository.py
python -I -m unittest discover -s tests -v
python -I -m unittest discover -s wp4_1/tests -v
python -I -m unittest discover -s wp4_4_5/tests -v
npm.cmd --prefix Truth-Guardian-Frontend test
```

Backend tests need the pinned requirements-service.txt closure. Full frontend build additionally requires the private exact Peacock JSON inputs; CI does not download them or fabricate replacements. Genuine integration requires all external model assets and sufficient RAM/VRAM. Prepared offline guards permit loopback only; Swagger CDN docs are outside offline certification. Lightweight hosted CI passed ([verified run](https://github.com/FarbodMirkazemi/Truth-Guardian/actions/runs/49859676214)).

Lightweight CI installs requirements-ci.txt and explicitly reports three skipped torch-framework probes. The other 31 backend tests run without importing torch; the full prepared-runtime suite of 34 passed separately. Scientific hardening/evaluation tests use the pinned small NumPy/SciPy/scikit-learn closure. No model or torch download is required for basic CI.

## Frontend test scopes

The frontend test suite is separated into two scopes:

- Source tests: 32 tests requiring no private external fixtures.
- External fixture tests: 3 tests requiring the exact authorized
  Peacock JSON resources.

Run the lightweight source tests:

```powershell
npm.cmd --prefix Truth-Guardian-Frontend test
```

After importing the exact authorized external resources, run:

```powershell
npm.cmd --prefix Truth-Guardian-Frontend run test:external
```

GitHub Actions runs the source test suite without downloading
private resources or fabricating replacement fixtures.

Local lightweight CI verification:

| Test suite | Passed | Failed | Skipped |
|---|---:|---:|---:|
| Frontend source | 32 | 0 | 0 |
| Repository | 9 | 0 | 0 |
| Lightweight backend | 31 | 0 | 3 |
| Regression | 8 | 0 | 0 |
| Total | 80 | 0 | 3 |

The three backend skips are intentional optional PyTorch checks.
External frontend tests are preserved separately and are not
included in these totals.

Hosted lightweight CI acceptance: PASS ([run #2](https://github.com/FarbodMirkazemi/Truth-Guardian/actions/runs/49859676214), commit `7222e79`).
