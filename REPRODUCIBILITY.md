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

Backend tests need the pinned requirements-service.txt closure. Full frontend build additionally requires the private exact Peacock JSON inputs; CI does not download them or fabricate replacements. Genuine integration requires all external model assets and sufficient RAM/VRAM. Prepared offline guards permit loopback only; Swagger CDN docs are outside offline certification. No hosted CI result is asserted.

Lightweight CI installs requirements-ci.txt and explicitly reports three skipped torch-framework probes. The other 31 backend tests run without importing torch; the full prepared-runtime suite of 34 passed separately. Scientific hardening/evaluation tests use the pinned small NumPy/SciPy/scikit-learn closure. No model or torch download is required for basic CI.
