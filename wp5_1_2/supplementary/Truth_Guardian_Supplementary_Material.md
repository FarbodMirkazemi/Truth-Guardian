---
title: "Truth Guardian: Technical and Scientific Supplement"
author: "Truth Guardian project — iWISE 2026 AI Challenge 4"
date: "Scientific documentation of v1.0.0-competition — 16 December 2026"
lang: en-US
---

# Scope and navigation

This supplement preserves the detailed experimental ledger and reusable assets behind the main report. All results are recorded historical results or explicitly derived from saved predictions. There is no new fitting, threshold selection or model promotion. Human validation was not performed. Original upstream human labels, project silver/AI labels and external provider labels remain separate.

# Appendix B — Dataset roles and supervision


**Table T10. Source-grouped research roles**

| Outer split | Role | Responses | Positive | Sources |
| --- | --- | --- | --- | --- |
| test | test | 2693 | 943 | 450 |
| train | backbone dev | 598 | 276 | 100 |
| train | calibration | 1245 | 540 | 208 |
| train | fit | 8189 | 3687 | 1370 |
| train | internal holdout | 1653 | 724 | 277 |
| train | pilot dev | 599 | 262 | 100 |
| train | threshold | 1241 | 557 | 208 |
| val | val | 1504 | 675 | 251 |

*Source: tables/datasets/research_roles.csv. Full-precision values are retained in the accompanying CSV.*


RAGTruth: 17,790 original responses, 68 exact duplicate removals, 17,722 frozen responses. Gold span total 14,289 is a different unit. WP2.1: 4,320 synthetic fit pairs and 1,080 synthetic development pairs from 600 sources. WP3.3: 5,100 SNLI human pairs; silver v1 7,091, silver v2 13,254. VitaminC: acquired 370,653 raw pairs; a post-lock 300-pair diagnostic only. RAGBench TechQA: 314 external responses in 157 source groups, 131 positive and 183 negative, using provider adherence labels. AI240: project automated annotation, excluded from model training. The exact acquisition revisions and raw file sizes are recorded in original dataset acquisition JSONs.

# Appendix C — Training and features


**Table T11. All recorded training runs**

| Run | Adaptation | Task | LR | Updates | Rows |
| --- | --- | --- | --- | --- | --- |
| final multitask | lora | multitask | 0.000200 | 2200 | 8189 |
| final response | partial | response | 2.000e-05 | 2400 | 8189 |
| final token | full | token | 1.000e-05 | 2050 | 8158 |
| pilot multitask large partial | partial | multitask | 2.000e-05 | 200 | 8189 |
| pilot multitask lora | lora | multitask | 0.000200 | 200 | 8189 |
| pilot multitask partial | partial | multitask | 2.000e-05 | 200 | 8189 |
| pilot multitask partial hard | partial | multitask | 2.000e-05 | 200 | 8189 |
| pilot multitask partial lambda1 | partial | multitask | 2.000e-05 | 200 | 8189 |
| pilot response full | full | response | 1.000e-05 | 200 | 8189 |
| pilot response partial | partial | response | 2.000e-05 | 200 | 8189 |
| pilot token full | full | token | 1.000e-05 | 200 | 8158 |
| pilot token partial | partial | token | 2.000e-05 | 200 | 8158 |

*Source: tables/models/all_recorded_training_runs.csv. Full-precision values are retained in the accompanying CSV.*


The final three runs use AdamW, weight decay 0.01, micro-batch one, accumulation four, clipped gradient norm one, CUDA bfloat16 autocast with FP32 parameters, and seed 20261213. Encoder LR is multiplied by five for heads. The linear schedule has 10% warmup. Checkpoint selection uses response F1 at 0.5 on 180 hash-selected development windows, including the token task. Loss task gates and token masks are specified in the main report. The twelve-run ledger records actual runs and does not imply all runs were promoted.

The complete 360-column feature dictionary is provided as tables/models/complete_hybrid_feature_dictionary.csv. Its three groups are 24 specialized, 329 NLI/response/evidence and seven typed diagnostics. Feature names and group assignments should be read from that file; they are not expanded into hundreds of unreadable columns in a printed table. Active logical parameter counts are in T03 and the full source CSV. Adapter file sizes, trainable counts and logical model counts are distinct.

# Appendix D — Complete comparative results

The following four tables reproduce all 53 model/population rows. Thresholds, assigned/own/common coverage, exposure fields, confusion matrices, AP, calibration diagnostics and additional metrics are retained in the complete machine-readable source CSV. A row is comparable only within its population and stated protocol. Historical Test has 2,672 scored of 2,693 assigned responses; excluded responses are not re-labeled.


**Table T15. External complete model comparison**

| Model | N | Precision | Recall | F1 | AUROC | Accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| clean hybrid | 314 | 0.468750 | 0.801527 | 0.591549 | 0.693447 | 0.538217 |
| exposed hybrid | 314 | 0.494845 | 0.732824 | 0.590769 | 0.641388 | 0.576433 |
| no nli | 314 | 0.472340 | 0.847328 | 0.606557 | 0.612272 | 0.541401 |
| nli only | 314 | 0.484979 | 0.862595 | 0.620879 | 0.713699 | 0.560510 |
| no numeric | 314 | 0.529703 | 0.816794 | 0.642643 | 0.740229 | 0.621019 |
| final response | 314 | 0.489899 | 0.740458 | 0.589666 | 0.665978 | 0.570064 |
| final token | 314 | 0.474790 | 0.862595 | 0.612466 | 0.604972 | 0.544586 |
| final multitask | 314 | 0.486911 | 0.709924 | 0.577640 | 0.614337 | 0.566879 |
| lettuce base | 314 | 0.502488 | 0.770992 | 0.608434 | 0.580883 | 0.585987 |
| lettuce large | 314 | 0.480392 | 0.748092 | 0.585075 | 0.620615 | 0.557325 |
| equal weight fusion | 314 | 0.478673 | 0.770992 | 0.590643 | 0.677804 | 0.554140 |

*Shared scored intersection within this population; own frozen thresholds. Full metric columns and exposure fields remain in the 53-row source CSV.*


**Table T16. Internal Holdout complete model comparison**

| Model | N | Precision | Recall | F1 | AUROC | Accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| clean hybrid | 1636 | 0.755181 | 0.805249 | 0.779412 | 0.877968 | 0.798289 |
| exposed hybrid | 1636 | 0.975000 | 0.915746 | 0.944444 | 0.984334 | 0.952323 |
| no nli | 1636 | 0.631068 | 0.897790 | 0.741163 | 0.854002 | 0.722494 |
| nli only | 1636 | 0.612245 | 0.787293 | 0.688822 | 0.757841 | 0.685208 |
| no numeric | 1636 | 0.635066 | 0.860497 | 0.730792 | 0.823688 | 0.719438 |
| final response | 1636 | 0.625146 | 0.741713 | 0.678459 | 0.783660 | 0.688875 |
| final token | 1636 | 0.665198 | 0.834254 | 0.740196 | 0.829052 | 0.740831 |
| final multitask | 1636 | 0.681176 | 0.799724 | 0.735705 | 0.846661 | 0.745721 |
| lettuce base | 1636 | 0.933793 | 0.935083 | 0.934438 | 0.985200 | 0.941932 |
| lettuce large | 1636 | 0.918768 | 0.906077 | 0.912378 | 0.972120 | 0.922983 |
| wp31 | 1636 | 0.633406 | 0.806630 | 0.709599 | 0.777938 | 0.707824 |
| wp32 | 1636 | 0.719388 | 0.779006 | 0.748011 | 0.853008 | 0.767726 |
| wp33 | 1636 | 0.617261 | 0.908840 | 0.735196 | 0.855316 | 0.710269 |
| equal weight fusion | 1636 | 0.896739 | 0.911602 | 0.904110 | 0.964781 | 0.914425 |

*Shared scored intersection within this population; own frozen thresholds. Full metric columns and exposure fields remain in the 53-row source CSV.*


**Table T17. Test complete model comparison**

| Model | N | Precision | Recall | F1 | AUROC | Accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| clean hybrid | 2672 | 0.682597 | 0.802757 | 0.737817 | 0.875774 | 0.798653 |
| exposed hybrid | 2672 | 0.811628 | 0.740191 | 0.774265 | 0.896801 | 0.847680 |
| no nli | 2672 | 0.570742 | 0.881230 | 0.692789 | 0.857929 | 0.724177 |
| nli only | 2672 | 0.556835 | 0.820785 | 0.663523 | 0.802951 | 0.706213 |
| no numeric | 2672 | 0.565217 | 0.854719 | 0.680456 | 0.832775 | 0.716692 |
| final response | 2672 | 0.564503 | 0.728526 | 0.636111 | 0.803311 | 0.705838 |
| final token | 2672 | 0.589984 | 0.799576 | 0.678973 | 0.817085 | 0.733159 |
| final multitask | 2672 | 0.629046 | 0.803818 | 0.705773 | 0.862492 | 0.763473 |
| lettuce base | 2672 | 0.727835 | 0.748674 | 0.738108 | 0.862158 | 0.812500 |
| lettuce large | 2672 | 0.795604 | 0.767762 | 0.781436 | 0.904193 | 0.848428 |
| wp31 | 2672 | 0.579851 | 0.823966 | 0.680683 | 0.805735 | 0.727171 |
| wp32 | 2672 | 0.652766 | 0.813362 | 0.724268 | 0.871037 | 0.781437 |
| wp33 | 2672 | 0.546482 | 0.922587 | 0.686391 | 0.872073 | 0.702470 |
| equal weight fusion | 2672 | 0.786667 | 0.813362 | 0.799791 | 0.918176 | 0.856287 |

*Shared scored intersection within this population; own frozen thresholds. Full metric columns and exposure fields remain in the 53-row source CSV.*


**Table T18. Val complete model comparison**

| Model | N | Precision | Recall | F1 | AUROC | Accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| clean hybrid | 1487 | 0.736917 | 0.771852 | 0.753980 | 0.859881 | 0.771352 |
| exposed hybrid | 1487 | 0.978159 | 0.928889 | 0.952888 | 0.987380 | 0.958305 |
| no nli | 1487 | 0.644912 | 0.863704 | 0.738442 | 0.837957 | 0.722260 |
| nli only | 1487 | 0.648058 | 0.791111 | 0.712475 | 0.788407 | 0.710155 |
| no numeric | 1487 | 0.655738 | 0.829630 | 0.732505 | 0.831511 | 0.724950 |
| final response | 1487 | 0.651882 | 0.718519 | 0.683580 | 0.783950 | 0.698050 |
| final token | 1487 | 0.674817 | 0.817778 | 0.739451 | 0.811327 | 0.738399 |
| final multitask | 1487 | 0.684697 | 0.768889 | 0.724355 | 0.831750 | 0.734364 |
| lettuce base | 1487 | 0.947917 | 0.943704 | 0.945805 | 0.985207 | 0.950908 |
| lettuce large | 1487 | 0.936556 | 0.918519 | 0.927450 | 0.977621 | 0.934768 |
| wp31 | 1487 | 0.660650 | 0.813333 | 0.729084 | 0.788506 | 0.725622 |
| wp32 | 1487 | 0.710778 | 0.771852 | 0.740057 | 0.850454 | 0.753867 |
| wp33 | 1487 | 0.624490 | 0.906667 | 0.739577 | 0.847915 | 0.710155 |
| equal weight fusion | 1487 | 0.903930 | 0.920000 | 0.911894 | 0.966045 | 0.919301 |

*Shared scored intersection within this population; own frozen thresholds. Full metric columns and exposure fields remain in the 53-row source CSV.*


# Appendix E — Diagnostics and statistics


**Table T12. Input-withholding results**

| Condition | Responses | F1 | Specificity | AUROC |
| --- | --- | --- | --- | --- |
| final response full | 60 | 0.690909 | 0.727273 | 0.817059 |
| final response without question | 60 | 0.666667 | 0.606061 | 0.803591 |
| final response reference withheld diagnostic | 60 | 0.730159 | 0.606061 | 0.789562 |
| final token full | 60 | 0.758621 | 0.727273 | 0.848485 |
| final token without question | 60 | 0.766667 | 0.696970 | 0.845118 |
| final token reference withheld diagnostic | 60 | 0.611765 | 0.030303 | 0.585859 |
| final multitask full | 60 | 0.758621 | 0.727273 | 0.864198 |
| final multitask without question | 60 | 0.757576 | 0.575758 | 0.840629 |
| final multitask reference withheld diagnostic | 60 | 0.611765 | 0.030303 | 0.679574 |

*Source: tables/experiments/input_ablations.csv. Full-precision values are retained in the accompanying CSV.*


**Table T13. AUROC bootstrap intervals**

| Comparator | 95% lower | 95% upper | Fusion wrong only | Comparator wrong only |
| --- | --- | --- | --- | --- |
| wp31 | 0.095856 | 0.129175 | 145 | 490 |
| wp32 | 0.037156 | 0.057551 | 123 | 323 |
| wp33 | 0.036709 | 0.056410 | 136 | 547 |
| clean hybrid | 0.034680 | 0.050619 | 92 | 246 |
| lettuce large | 0.007006 | 0.020788 | 84 | 105 |
| exposed hybrid | 0.013928 | 0.028870 | 97 | 120 |

*Source: tables/statistics/original_cluster_intervals.csv. Full-precision values are retained in the accompanying CSV.*


**Table T14. Genuine near-threshold error records**

| Response ID | Gold label | Fusion score | Error type | Threshold distance |
| --- | --- | --- | --- | --- |
| 9078 | 0 | 0.502663 | false positive | 0.000274 |
| 2738 | 0 | 0.503064 | false positive | 0.000675 |
| 6049 | 0 | 0.503150 | false positive | 0.000761 |
| 8666 | 0 | 0.504367 | false positive | 0.001978 |
| 11289 | 1 | 0.498908 | false negative | 0.003481 |
| 13159 | 0 | 0.508413 | false positive | 0.006024 |
| 6168 | 0 | 0.508459 | false positive | 0.006070 |
| 9003 | 0 | 0.508757 | false positive | 0.006368 |
| 5683 | 0 | 0.509282 | false positive | 0.006893 |
| 184 | 1 | 0.494882 | false negative | 0.007507 |
| 4209 | 0 | 0.510636 | false positive | 0.008247 |
| 14399 | 0 | 0.511932 | false positive | 0.009543 |

*Source: tables/experiments/threshold_proximity_error_ids.csv. Full-precision values are retained in the accompanying CSV.*


Bootstrap reproduction uses 450 source groups and 2,000 draws per comparison. For each draw sample 450 groups with replacement, concatenate every response in each sampled group, then compute paired fusion-minus-comparator F1 and AUROC. Reset RNG seed 20261215 for each comparator. Quantiles 0.025 and 0.975 form pointwise percentile intervals. The replay file records exact agreement to 1e-12. Its resampled deltas are available in source/chart-data/bootstrap_replay_deltas.csv. No training or search uncertainty is captured; intervals are not simultaneous. The six McNemar tests are descriptive because response-level independence is not established.

The MiniCheck pilot used 144 Train responses, 24 source groups. Mean group F1 was 0.746032, with gain −0.002818 and interval [−0.071018, 0.065467]. The fixed half-weight complement had F1 0.697452, gain −0.051398 and interval [−0.099209, −0.014180]. It was not expanded. VitaminC diagnostic accuracy/macro F1 were 0.716667/0.718279 for original NLI and 0.683333/0.686068 for the adapted variant, on 300 pairs. Neither diagnostic is an independent human-labeled response evaluation of the final fusion.

# Appendix F — API and operational contract

Verified service endpoints are GET /api/v1/health, GET /api/v1/ready, GET /api/v1/model and POST /api/v1/analyze. The Next.js proxy exposes only health, ready, model and analyze operations, and forwards to a fixed loopback backend. The analysis request waits for an internal future; no polling job-status endpoint is implemented. Readiness is distinct from health. Requests include question, answer and supplied references; results include model/policy identity, a non-probabilistic score when available, verdict, claims/evidence, spans and explicit status/errors. Missing evidence is not assigned a negative label. Host/origin rules, bounded input/work and memory-only work state are scope-limited controls. One inference worker and two waiting jobs bound work; native model execution is not generally force-cancellable.

Unicode offsets are validated against the original answer and converted to UTF-16 for JavaScript rendering. The interface's corrected-answer region is a non-generative preview, not a separately validated answer-generation system. No new external retrieval or correction capability is claimed.

# Appendix G — Reproducibility and attribution

Run extract_evidence.py and replay_statistics.py using the preserved release environment with pyarrow, pandas, NumPy, scipy and scikit-learn. Run generate_figures.py and build_documents.py using the bundled Python plus the task-local build dependencies listed in BUILD_REQUIREMENTS.txt. Tectonic compiles the editable LaTeX; Pandoc 3.9 creates DOCX with editable equations and IEEE bibliography. Microsoft Word renders the DOCX for visual review. Fonts are system Times New Roman and Arial, and Matplotlib DejaVu Sans. Font binaries are not redistributed. Graphviz diagrams retain DOT and SVG sources. First-time TeX/dependency preparation may require network access; this publication build is not an offline installation bundle.

The report bibliography contains 22 verified references. ACL/Crossref/arXiv metadata and the pinned local Lettuce card support their identities; a local-card verification is not mislabeled as a successful HTTP fetch. IEEE CSL comes from the official Citation Style Language style repository. Licensing and notices for all model/data/software resources remain governed by their upstream terms. No author roster, affiliations or organizer approval are invented.

The release ZIP, frozen policy, model manifest and all existing checkpoints are preserved. No Git commit, tag, branch, remote or application source is changed by this phase. Report and figure outputs remain under wp5_1_2. The evidence inventory and source hash index make important findings traceable without copying raw corpora or model weights. Complete research repository redistribution is not cleared.

# Appendix H — Additional figures and recorded screenshots


![](../figures/models/F08_wp3.png){width=4.985in}

**Figure S1 (F08). WP3.1 baseline.** WP3.1 baseline. Arrows denote implemented processing or artifact dependencies, not causal experimental effects. Source: wp3_1/src/truth_guardian_wp3/scoring.py.


![](../figures/datasets/C02_class_distribution.png){width=6.450in}

**Figure S2 (C02). Class distribution.** All 17,722 frozen responses; positive means hallucination. Source: wp3_4/data/response_training.parquet.


![](../figures/datasets/C05_gold_span_counts.png){width=6.450in}

**Figure S3 (C05). Gold span counts.** Descriptive frozen-corpus distribution; logarithmic response-count axis. Source: wp3_4/data/response_training.parquet.


![](../figures/datasets/C04_enhanced_extraction_units.png){width=6.450in}

**Figure S4 (C04). Enhanced extraction units.** WP3.2 segmentation units; these differ from original WP1 extraction counts. Source: wp3_2/artifacts/test_features.parquet.


![](../figures/datasets/C06_original_gold_span_categories.png){width=6.450in}

**Figure S5 (C06). Original gold span categories.** 14,289 original dataset spans; counts are not response labels. Source: wp1/data/processed/test_clean.parquet.


![](../figures/results/C07_common_historical_test_metrics.png){width=6.450in}

**Figure S6 (C07). Common historical Test metrics.** Shared scored cohort n=2,672 of 2,693 assigned; own frozen thresholds; historical exposure applies. Source: wp3_6/WP3_6_MODEL_COMPARISON.csv.


![](../figures/results/C09_frozen_operating_points.png){width=6.450in}

**Figure S7 (C09). Frozen operating points.** Positive class is hallucination; thresholds differ across model families. Source: wp3_6/WP3_6_MODEL_COMPARISON.csv.


![](../figures/results/C12_confusion_matrices.png){width=5.397in}

**Figure S8 (C12). Confusion matrices.** Rows actual; columns predicted; positive hallucination; shared historical Test cohort. Source: wp3_6/WP3_6_MODEL_COMPARISON.csv.


![](../figures/results/C15_descriptive_threshold_sensitivity.png){width=6.450in}

**Figure S9 (C15). Descriptive threshold sensitivity.** Retrospective Test plot, never used to choose or alter the frozen threshold. Source: wp3_4/predictions/all_policy_evaluation.parquet.


![](../figures/results/C16_component_complementarity.png){width=6.450in}

**Figure S10 (C16). Component complementarity.** Each point is a response. Scatter is descriptive, not evidence of independent component errors. Source: wp3_4/predictions/all_policy_evaluation.parquet.


![](../figures/performance/C23_later_long_evidence_fixture.png){width=6.450in}

**Figure S11 (C23). Later long evidence fixture.** Separate WP4.6 campaign; do not merge with C21 into a pooled latency estimate. Source: wp4_6.


![](../figures/screenshots/S01.png){width=6.450in}

**Figure S12 (S01). Workspace.** Illustrative recorded interface view. Source: wp4_6/screenshots/release/home-workspace.png.


![](../figures/screenshots/S02.png){width=6.450in}

**Figure S13 (S02). Reference entry.** Illustrative recorded reference-entry dialog. Source: wp4_6/screenshots/release/reference-dialog.png.


![](../figures/screenshots/S05.png){width=4.743in}

**Figure S14 (S05). CUDA mixed case.** Recorded genuine CUDA engineering fixture. Source: wp4_6/screenshots/cuda_mixed.png.


![](../figures/screenshots/S06.png){width=5.770in}

**Figure S15 (S06). Abstention and Unicode.** Recorded genuine missing-evidence and Unicode workflow. Source: wp4_6/screenshots/live-abstention-unicode.png.


# Appendix I — Technical reference tables


**Table T19. Encoder architecture comparison**

| Family | Layers | Hidden | Heads | FFN | Native limit |
| --- | --- | --- | --- | --- | --- |
| ModernBERT base | 22 | 768 | 12 | 1152 | 8192 |
| Lettuce Large | 28 | 1024 | 16 | 2624 | 8192 |

*Actual pinned encoder configurations; native limit is not the deployment window budget.*


**Table T20. Metric interpretation**

| Measure | Unit | Threshold | Meaning |
| --- | --- | --- | --- |
| Accuracy | Response | Fixed | Fraction of labels matched |
| Hallucination F1 | Response | Fixed | Positive precision/recall harmonic mean |
| Macro F1 | Response | Fixed | Equal mean of class F1 |
| AUROC | Response score | Across cutoffs | Positive/negative ranking |
| AP | Response score | Across cutoffs | Recall-increment weighted precision |
| Coverage | Response | Scoring eligibility | Scored divided by assigned |

*Equations (7)–(11); AP is not trapezoidal PR area.*


**Table T21. Inspected error observations**

| ID | Observed outcome | Evidence type | Interpretation status |
| --- | --- | --- | --- |
| 9078 | False positive, 0.502663 | Attributes plus reviews | Fragmented support mechanism is hypothetical |
| 2738 | False positive, 0.503064 | Long event narrative | Benchmark disagreement retained |
| 11289 | False negative, 0.498908 | Structured attributes and reviews | Gold subtle unsupported qualifier at [0,38) |

*Original response_training.parquet rows inspected contextually; concise paraphrases, not a human-adjudicated taxonomy.*


**Table T22. Engineering verification scopes**

| Evidence | Recorded scope | Interpretation |
| --- | --- | --- |
| Runtime manifest | 176 files | Identity, not accuracy |
| Release checksums | 25 files | ZIP unchanged |
| Recovery preservation | 3 checkpoints | Historical recovery retained |
| Release tests | 129 = 122 + 7 | Overlapping campaign |
| Mock browser checks | 19 checks | Mocked behavior |
| Genuine browser fixtures | 8 per device; 7 scored | Includes missing evidence |
| Closeout regression | 88 passed | Do not sum as unique with 129 |

*Source: FINAL_ENGINEERING_CLOSEOUT.md and original campaign receipts. Current publication-preservation receipt is separate.*


**Table T23. Runtime conditions**

| Component | Recorded configuration | Condition |
| --- | --- | --- |
| Host | Windows 11; 16 GB RAM | Memory headroom required |
| CPU | i5-13420H; 12 logical | Short fixture may be faster |
| GPU | RTX 4050 Laptop; 6141 MiB | CUDA longer-input advantage |
| Python / torch | 3.12.9 / 2.6.0+cu124 | Prepared isolated environment |
| Transformers / sklearn | 4.48.3 / 1.7.2 | Pinned runtime |
| Queue | 1 worker; 2 waiting | Bounded workload |
| Assets | External pinned models | Not bundled in application ZIP |

*Recorded deployment environment, not minimum universal system requirements.*


**Table T24. Dataset roles and label provenance**

| Resource | Actual unit/count | Role | Label provenance |
| --- | --- | --- | --- |
| RAGTruth frozen | 17722 responses | Fit/development/historical evaluation | Original dataset human |
| WP2.1 local synthesis | 4320 fit + 1080 dev pairs | NLI adaptation | Programmatic synthetic |
| SNLI local subset | 5100 NLI pairs | WP3.3 adaptation | Original dataset human |
| RAG-derived silver v2 | 13254 pairs | WP3.3 silver supervision | Programmatic silver |
| VitaminC diagnostic | 300 NLI pairs | Post-lock diagnostic only | Dataset-provided labels |
| RAGBench TechQA | 314 responses | External diagnostic only | Provider-generated adherence |
| AI240 | 240 annotation records | Excluded from model training | Project automated |

*Counts refer to different units and must not be added as one training-set size.*


# Appendix J — Conditions carried forward

Historical evaluation exposure; no new human validation; unknown independent generalization; uncalibrated fusion scores; conditional coverage; limited domain and rare-case evidence; constrained long-window and memory behavior; device-dependent precision; unresolved data/model/source redistribution rights; unverified eligibility/registration/submission status; incomplete roster; AI-assistance disclosure; and prepared-dependency/offline-installation requirements all remain in effect. The next phase is presentation preparation using the selected assets, not new model development.
