# Truth Guardian v1.0.1-competition

Official competition source release for iWISE 2026 AI Challenge 4.

Truth Guardian is an evidence-relative hallucination detection system
using specialized encoders, natural language inference, and score fusion.

## Release Highlights

- Approved K12 visual identity, application icons, and portable wordmarks.
- Integrated Next.js frontend and FastAPI inference backend.
- Frozen equal-weight fusion detection model.
- Scientific report, supplementary documentation, and editable visualizations.
- Installation, reproducibility, API, and runtime acquisition documentation.
- Verified source integrity and successful hosted lightweight CI.
- Public source distribution with documented intellectual property rights.

## Scientific Results

The frozen detection model combines Lettuce Large and Clean Hybrid
using equal-weight score fusion.

Historical evaluation on 2,672 responses:

| Metric | Result |
| --- | ---: |
| Accuracy | 85.63% |
| Balanced Accuracy | 84.65% |
| Precision | 78.70% |
| Recall | 81.30% |
| F1-score | 80.00% |
| Macro F1-score | 84.39% |
| AUROC | 91.80% |
| Average Precision | 87.73% |

The historical evaluation is exposure affected.
Independent generalization remains unestablished.
Detection scores are uncalibrated and must not be interpreted
as probabilities.

The frozen decision threshold is 0.502388896556772.

## Verification

- Genuine CPU and CUDA inference verified on the prepared Windows system.
- Exact reference outputs preserved.
- Hosted lightweight GitHub Actions checks passed.
- Public source integrity and documentation links verified.

Hosted CI does not execute the full external-model inference pipeline.

## Runtime Requirements

This release distributes source code and scientific documentation.
It does not include restricted datasets, model weights, or private fixtures.

Full inference requires exact authorized external runtime assets.
Installation requires online dependency acquisition.
Prepared runtime operation supports offline execution.

See INSTALLATION.md and RUNTIME_ASSET_ACQUISITION.md for details.

## Project Team

- Seyed Farbod Mirkazemi - Lead AI Developer and Project Integration Lead
- Atiye Pourelm Langroudi - Data Engineering Specialist
- Niusha Adib Basmenj - Model Evaluation and UI Developer

## Intellectual Property

Copyright (c) 2026 Truth Guardian project contributors.

Original team-authored materials are All Rights Reserved.
Third-party resources remain subject to their respective licenses.

See LICENSE and THIRD_PARTY_NOTICES.md.

## Release Scope

This is a branding, engineering, documentation, and source distribution
release, not a new scientific model.

The original v1.0.0-competition research release remains unchanged.

Competition submission and administrative acceptance are separate
from publication of this source release.
