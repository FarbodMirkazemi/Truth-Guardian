<picture>
  <source media="(prefers-color-scheme: dark)" srcset="Truth-Guardian-Frontend/public/branding/k12-wordmark-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="Truth-Guardian-Frontend/public/branding/k12-wordmark-light.svg">
  <img src="Truth-Guardian-Frontend/public/branding/k12-wordmark-light.png" width="360" alt="Truth Guardian">
</picture>

# Truth Guardian

[![Lightweight CI](https://github.com/FarbodMirkazemi/Truth-Guardian/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/FarbodMirkazemi/Truth-Guardian/actions/workflows/checks.yml)

**Evidence-relative hallucination detection with specialized encoders, natural language inference and score fusion.** Prepared for iWISE 2026 AI Challenge 4. Version 1.0.2-competition is a visual branding patch; the scientific model is unchanged.

AI answers can sound credible while contradicting or going beyond their supplied sources. Truth Guardian helps a reviewer inspect that gap: provide a question, answer and reference text to obtain an evidence-relative decision, an uncalibrated fusion score, suspect spans and provisional claim/evidence relationships. It does not generate corrected answers, retrieve the open web or certify factual truth.

> Publication candidate for owner review. Original team-authored materials are All Rights Reserved. See [LICENSE](LICENSE). Exact owner-supplied model artifacts are required; this archive alone cannot perform inference. See [license decisions](LICENSE_DECISION_REPORT.md) and [resource setup](RUNTIME_ASSET_ACQUISITION.md).

## See the application

![Genuine branded CPU result](assets/screenshots/cpu_cold_supported.png)

This is a genuine engineering fixture, not benchmark validation. The app preserves original answer offsets, accepts TXT uploads and multiple references, handles Unicode, and returns an explicit unscored outcome when evidence is unavailable. CPU and CUDA are selected explicitly; no silent model fallback occurs.

## Scientific approach and architecture

![Implemented architecture](wp5_1_2/figures/architecture/F02_overall_architecture.svg)

Next.js/React communicates through a constrained proxy with local FastAPI. One persistent inference worker and two waiting jobs bound work. Input validation, paired evidence windows and the frozen model produce a structured response. Claim-level NLI explanations and token-localization signals are distinct from the final response-level decision.

Clean Hybrid combines 24 specialized-detector summaries, 329 NLI/response/evidence features and seven typed diagnostics. Its three ModernBERT-base detectors use partial response tuning, full token tuning and rank-8 multitask LoRA. The final histogram gradient boosting classifier is fused equally with externally trained Lettuce Large. The operational score clips each nominal raw component to [1e-7, 1−1e-7], then averages 50%/50%; hallucination is score **>= 0.502388896556772**. No additional fusion calibration is applied.

## Data and historical results

RAGTruth contributes 17,722 frozen responses after 68 exact duplicate removals. Upstream human labels, project silver/AI annotations and external provider labels have different provenance. The separate AI240 annotation set was excluded from model training.

| Measure | Final historical common Test |
|---|---:|
| Scored / assigned responses | 2,672 / 2,693 |
| Accuracy | 85.6287% |
| Balanced accuracy | 84.6530% |
| Precision | 78.6667% |
| Recall | 81.3362% |
| Hallucination F1 | 79.9791% |
| Macro F1 | 84.3854% |
| AUROC | 0.918176 |
| Average precision | 0.877288 |

These are exposure-affected historical results, not an independent generalization estimate. All 53 comparison rows and 1,431 metric cells were replayed from saved predictions; six source-cluster bootstrap comparisons were reproduced. External TechQA provider-label diagnostics, refitted ablations and engineering latency measurements are separate evidence. The score is not a calibrated probability. See the [complete ledger](wp5_1_2/tables/experiments/all_historical_comparisons.csv) and [scientific report](wp5_1_2/report/Truth_Guardian_Scientific_Report.pdf).

## Install and start

Verified platform: Windows x64, Python 3.12.9, Node 24.18.0/npm 11.16.0. The recorded host is a 16-GB laptop with RTX 4050 Laptop 6-GB GPU; substantial paging/headroom may be necessary. Linux/macOS have not been verified. Allow roughly 6.42 GB external assets, 5.34 GB Python dependencies, frontend dependencies/build and installation/paging headroom; 30 GB free is recommended for a fresh setup.

Obtain all exact manifest assets through an authorized handoff or the listed pinned upstream revisions. Project-trained classifiers/adapters and dataset-derived examples are not all publicly downloadable. Do not retrain or substitute models to bypass verification.

```powershell
.\Install-TruthGuardian.ps1 -AssetSource 'D:\Approved Truth Guardian assets' -Python python
.\Start-TruthGuardian.ps1 -Device cpu -CheckOnly
.\Start-TruthGuardian.ps1 -Device cpu -Open
# Or explicitly choose CUDA:
.\Start-TruthGuardian.ps1 -Device cuda -Open
```

Frontend: http://127.0.0.1:3000 ; backend: http://127.0.0.1:8766 . Enter `q` in the launcher terminal for controlled shutdown. First inference lazily loads the neural components; readiness alone is not a warm-up. Installation uses the network; prepared runtime operation is offline. See [installation](INSTALLATION.md), [quick start](QUICK_START.md), [user guide](USER_GUIDE.md) and [troubleshooting](TROUBLESHOOTING.md).

## API example

```powershell
$body = @{question='Describe the Neral museum.'; response='The Neral museum has 23 halls.'; reference_context=@(@{doc_id='1';text='The Neral museum has 23 halls.'})} | ConvertTo-Json -Depth 5
Invoke-RestMethod -Uri 'http://127.0.0.1:8766/api/v1/analyze' -Method Post -ContentType 'application/json' -Body $body
```

GET `/api/v1/health`, `/api/v1/ready`, `/api/v1/model`; POST `/api/v1/analyze`. The analysis HTTP request awaits an internal future; no polling job-status API exists. Readiness, resource/input errors, queue saturation and missing evidence are explicit. [API reference](API_REFERENCE.md).

## Repository map

| Path | Purpose |
|---|---|
| Truth-Guardian-Frontend/ | Existing branded Next.js interface, proxy and frontend tests |
| wp4_1/src/ | FastAPI contracts, queue and frozen model orchestration |
| wp3_1/, wp3_2/, wp3_4/, wp3_handoff/ | Required frozen wrappers/preprocessing; historical import paths preserved |
| wp3_6/ | Frozen policy, model manifest and dependency requirements |
| release_tools/, locks/ | Isolated install, artifact import/verification and owned-process launch |
| wp5_1_2/ | Report, supplement, 46 visual assets, 24 numbered tables and editable/reproducibility sources |
| assets/, manifests/, tests/, scripts/ | Approved branding, genuine screenshots, inventory and lightweight verification |

No original Git database, model weights, raw corpora, training checkpoints, venv, node_modules or compiled frontend is included. See [architecture](ARCHITECTURE.md), [model card](MODEL_CARD.md) and [dataset/resource guide](DATASET_AND_RESOURCE_GUIDE.md).

## Scientific documentation and reproducibility

Read the [45-page scientific report](wp5_1_2/report/Truth_Guardian_Scientific_Report.pdf), [21-page supplement](wp5_1_2/supplementary/Truth_Guardian_Supplementary_Material.pdf), [visualization gallery](wp5_1_2/visualization-catalog/index.html) and [85-claim evidence inventory](wp5_1_2/evidence/SCIENTIFIC_EVIDENCE_INVENTORY.csv). Editable Word, Markdown, LaTeX, BibTeX, DOT and SVG are included. Scientific documents describe the frozen v1.0.0 model; application branding is v1.0.1. [Reproducibility levels and commands](REPRODUCIBILITY.md) distinguish chart rebuilding, metric replay with private research inputs, inference and historical training. Lightweight source CI passed on GitHub Actions ([verified run](https://github.com/FarbodMirkazemi/Truth-Guardian/actions/runs/49859676214), commit `7222e79`).

## Team Members and Contributions

Truth Guardian was developed as a collaborative research and engineering project for the iWISE 2026 AI Challenge 4.

| Team Member | Role | Responsibilities |
|---|---|---|
| Seyed Farbod Mirkazemi | Lead AI Developer & Project Integration Lead | Model development, optimization, ensemble fusion, system integration, final model preparation, release engineering and project finalization |
| Atiye Pourelm Langroudi | Data Engineering Specialist | Dataset preparation, data preprocessing and dataset management |
| Niusha Adib Basmenj | Model Evaluation & UI Developer | Model evaluation, performance analysis, user interface design and development |

### Acknowledgments

The project acknowledges the original authors of the datasets, pretrained models, architectures and open-source software used throughout its development.

AI-assisted development tools, including OpenAI Codex, supported implementation, debugging, verification, documentation and release preparation.

## Citation

Use the repository's [CITATION.cff](CITATION.cff), together with the original resource papers cited in [references.bib](wp5_1_2/report/references.bib).

Repository: https://github.com/FarbodMirkazemi/Truth-Guardian


## Scope, security and rights

Historical exposure, uncalibrated scores, extraction/evidence omissions, rare-case/domain uncertainty, window limits, device precision and native memory failures remain limitations. The local controls are not an unlimited adversarial sandbox. Do not use this evidence as safety-critical validation. The team has selected an All Rights Reserved policy. Third-party redistribution clearance and competition administration remain separate requirements. [Third-party notices](THIRD_PARTY_NOTICES.md), [resource matrix](RESOURCE_LICENSE_MATRIX.csv), [security](SECURITY.md), [changelog](CHANGELOG.md).
