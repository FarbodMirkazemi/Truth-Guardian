# Truth Guardian v1.0.2 — Branding and Visual Integration Patch

This visual-only update improves integration of the approved Truth Guardian K12 identity with genuinely transparent logo assets, refined responsive header placement, and theme-compatible GitHub branding.

## Changes

- Transparent light/dark horizontal wordmarks in SVG, PNG and lossless WebP.
- Transparent vector/PNG symbols for narrow layouts, retaining the approved K12 geometry, proportions, colors and strokes.
- Natural application-header integration and improved responsive placement at 320–1920 px.
- Theme-aware GitHub README branding with repository-relative paths and a PNG fallback.
- Original favicon/application-icon containers preserved.

Portable SVG wordmarks retain vector symbols with embedded high-resolution, original Windows-rendered wordmark glyphs. No substituted typography or proprietary font files are distributed. No Social Preview image is included.

## Unchanged scientific system

Detection models, architecture, trained/pretrained parameters, feature extraction, tokenization, preprocessing/postprocessing, API semantics and scientific results are unchanged. The frozen model is 0.5 Lettuce Large + 0.5 Clean Hybrid, with threshold >= 0.502388896556772 and no added fusion calibration.

Local verification: 35 frontend tests and optimized production build passed; genuine CPU/CUDA reference analyses and five consecutive CUDA analyses passed; all eight reference-score deltas are zero, with decisions, claims, spans and annotations matching. All 176 runtime resources, 74 inference-bearing source files, 421 scientific-publication files and original approved artwork are unchanged. Prepared-runtime offline operation and clean shutdown passed. Existing exposure/generalization, annotation/human-validation and operational limitations remain.

Hosted checks cover the lightweight source, frontend and backend-contract suite; they do not execute external-model inference. The final main commit must pass hosted checks before tagging/release publication.

## Distribution and rights

Release packages distribute public source, application source and scientific documentation only. Restricted model weights, raw datasets, private fixtures, proprietary fonts and the owner-only branding package are excluded. Full inference requires the exact authorized external runtime assets described in INSTALLATION.md and RUNTIME_ASSET_ACQUISITION.md. The prepared runtime operates offline; initial installation/resource acquisition is separate.

Original team-authored materials remain All Rights Reserved. Team attribution, LICENSE, THIRD_PARTY_NOTICES.md and resource-specific rights are unchanged. This is not a new scientific evaluation or a redistribution-rights clearance. The v1.0.1 release and its tag/assets remain intact.
