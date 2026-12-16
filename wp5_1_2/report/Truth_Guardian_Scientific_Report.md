---
title: "Truth Guardian: Evidence-Relative Hallucination Detection with Specialized Encoders, Natural Language Inference and Score Fusion"
author: "Truth Guardian project — iWISE 2026 AI Challenge 4"
date: "Scientific documentation of v1.0.0-competition — 16 December 2026"
lang: en-US
---

# Abstract {.unnumbered}

Truth Guardian evaluates whether a generated answer is supported by supplied references. The frozen application combines a specialized external token detector, Lettuce Large, with a locally developed Clean Hybrid feature classifier. Each contributes half of an uncalibrated response score, with a fixed decision threshold of 0.502388896556772. The study integrates claim extraction, evidence selection, three-class natural language inference (NLI), response and span supervision, source-grouped evaluation, and local CPU/CUDA deployment. The data engineering pipeline retains 17,722 RAGTruth responses after removing 68 exact duplicates. On the shared scored historical Test cohort of 2,672 responses, the final fusion achieves precision 0.786667, recall 0.813362, hallucination-class F1 0.799791, accuracy 0.856287, AUROC 0.918176, and average precision 0.877288. All 53 recorded model/population result rows were recomputed from saved predictions. Six paired, 2,000-replicate source-cluster bootstrap comparisons were reproduced exactly. These results remain affected by prior research exposure and external checkpoint fitting on RAGTruth; they do not establish independent generalization. A 314-response RAGBench TechQA diagnostic uses provider-generated adherence labels, and no new project human validation was performed. Engineering evidence supports a bounded local application with verified release assets and device-dependent numerical behavior. The contributions are a traceable integration and evaluation methodology, an operational hybrid detector, and an explicit account of its scientific and deployment limits.

**Keywords:** hallucination detection; evidence grounding; natural language inference; ModernBERT; score fusion; RAGTruth; reproducibility.

# Reading guide {.unnumbered}

This report describes the approved v1.0.0-competition release at main commit cfe9415fb6cfac369f32058f503f98a30f04b245. Research-stage artifacts remain authoritative for historical experiments. Asset identifiers F, C and S identify reusable diagrams, charts and screenshots; report figure numbers follow their order of appearance. Tables have stable T identifiers shared with the supplementary material. The evidence inventory supplies exact source paths, experiment scopes and verification status. Numeric tables retain full precision in the accompanying CSV files; prose rounds values for readability.

Attribution is limited to available records. The WP1 contribution record credits Atiyeh with the original WP1 implementation and documents Codex AI assistance for later corrections. A verified full participant roster and institutional affiliations were not supplied. AI-assisted implementation, annotation, analysis and writing must be disclosed by the submitting team. This report does not assign unverified contributions to named people.

# Abbreviations {.unnumbered}

AI, artificial intelligence; AP, average precision; API, application programming interface; AUROC, area under the receiver operating characteristic curve; BM25, lexical relevance scoring method; CE, cross entropy; CI, confidence interval; CLS, sequence-start representation; CPU, central processing unit; CUDA, NVIDIA parallel computing platform; FP/FN, false positive/negative; GPU, graphics processing unit; LoRA, low-rank adaptation; NLI, natural language inference; RAG, retrieval-augmented generation; RSS, resident set size; TP/TN, true positive/negative; UTF-16, Unicode encoding used by JavaScript string indices; VRAM, GPU memory; WP, work package.

# List of figures {.unnumbered}

1. F01 — Research overview.

2. F13 — Distinct output units.

3. F03 — Dataset structure.

4. C01 — Frozen response splits.

5. F04 — Data engineering units.

6. C03 — Response length.

7. F05 — Claim extraction.

8. F06 — Evidence selection.

9. F07 — Natural language inference.

10. F09 — Clean Hybrid.

11. F10 — Lettuce Large.

12. F02 — Overall architecture.

13. F11 — Final score fusion.

14. F12 — Inference windows.

15. C08 — Historical Test F1 comparison.

16. C10 — ROC curves.

17. C11 — Precision recall curves.

18. C13 — Final fusion confusion matrix.

19. C14 — Fusion score distribution.

20. C24 — External domain diagnostic.

21. C17 — Input withholding diagnostic.

22. C18 — Refitted family comparisons.

23. C19 — Recorded blend alternatives.

24. C20 — Paired source bootstrap intervals.

25. F14 — Frontend and backend.

26. F16 — Request sequence.

27. S03 — CPU live result.

28. S04 — CPU evidence display.

29. C21 — Matched local latency measurements.

30. C22 — Recorded runtime memory.

31. F15 — Local runtime deployment.

# List of tables {.unnumbered}

T01. Frozen response splits.

T02. Original corrected WP1 extraction units.

T03. Active logical neural parameter inventory.

T04. Completed final training runs.

T05. Principal historical common-Test comparison.

T06. Final frozen operating point.

T07. Controlled retrieval diagnostic.

T08. Paired source-bootstrap F1 intervals.

T09. Matched WP4.4–4.5 latency campaign.



# Chapter 1 — Introduction

## 1.1 Evidence-relative reliability

Generated language can remain fluent while adding a statement that the supplied material does not justify. In a document-grounded workflow, the relevant question is whether an answer follows from the reference, rather than whether it resembles common knowledge. Surveys distinguish several hallucination settings and highlight the difficulty of evaluating factuality consistently [@hallucinations]. Truth Guardian therefore treats its reference set as an explicit boundary: support is assessed relative to that set and to the question asked.

This boundary matters for interpretation. An externally true statement can be unsupported by the provided documents. Conversely, faithfully reproducing an inaccurate reference does not establish real-world truth. The application does not search the web to resolve every dispute, generate a replacement answer, or provide an independent fact-checking service. It accepts a question, a generated answer and references, and returns a grounded analysis with a response decision, score, claims, evidence relationships and available localized spans.

## 1.2 Objectives and contributions

The research asks whether complementary evidence-sensitive models improve response-level detection over an NLI-centered baseline, how token and response supervision can be combined under limited hardware, and whether a frozen research policy can support an inspectable local application. The engineering objective is a bounded, reproducible demonstration rather than unrestricted server throughput. These questions connect the data pipeline, model experiments and interface: extraction determines what is analyzed, evaluation determines what can be claimed, and display determines how a user interprets that analysis.

The principal contributions are a source-traceable pipeline, controlled historical comparisons on common cohorts, a documented fusion policy, and a CPU/CUDA deployment with explicit uncertainty and resource limits. These are project-level integration and methodological contributions. The project does not introduce the Transformer, NLI, LoRA, gradient boosting or score averaging, and the evidence does not establish global novelty or state of the art. Figure F01 summarizes the sequence from frozen inputs to the scientific handoff.


![](../figures/methodology/F01_research_overview.png){width=3.384in}

**Figure 1 (F01). Research overview.** Research overview. Arrows denote implemented processing or artifact dependencies, not causal experimental effects. Source: wp3_6/WP3_6_MODEL_COMPARISON.csv.



# Chapter 2 — Background and Related Work

## 2.1 Encoders, grounding and NLI

Transformers model token interactions through attention [@attention]. BERT established bidirectional encoder pretraining [@bert], while RoBERTa examined training choices [@roberta]. DeBERTa and DeBERTaV3 provide the backbone family used by the legacy NLI components [@deberta; @debertav3]. ModernBERT provides the encoder family for the project’s specialized response and token detectors [@modernbert]. These publications explain the inherited architectures; they do not validate the current ensemble or its threshold.

NLI classifies the relationship between a premise and a hypothesis as entailment, contradiction or neutrality. SNLI supplies human-labeled sentence pairs [@snli]; MultiNLI broadens genre coverage [@mnli]; ANLI emphasizes difficult examples [@anli]; WANLI explores a human–machine data construction approach [@wanli]. Truth Guardian uses evidence as premise and a candidate claim as hypothesis. Neutrality indicates insufficient support under the model, not proof that the claim is false. Claim decomposition can expose localized inconsistencies, but errors in extraction or evidence selection can propagate into NLI.

FEVER studies evidence-based claim verification [@fever]. VitaminC tests sensitivity to factual revisions [@vitaminc]. They inform the discussion of evidence and contrastive supervision; their presence in research documentation does not imply that every corpus was used for local training. Sentence-BERT is relevant to semantic evidence representations in the earlier pipeline [@sbert], and BM25 supplies lexical ranking [@bm25]. Neither a retrieval score nor embedding similarity is itself an entailment verdict.

## 2.2 Hallucination supervision and specialized detectors

RAG methods condition generation on retrieved information [@rag], but supplied context does not guarantee a supported answer. RAGTruth provides response and span annotations for grounded generation [@ragtruth]. It is the central benchmark and source of original human supervision here. MiniCheck is a specialized consistency-checking approach [@minicheck]; its local pilot did not justify adoption. Lettuce Large is an externally trained detector documented by a pinned model card [@lettuce]. The actual checkpoint configuration, rather than imperfect card metadata, determines the architecture described in this report.

RAGBench supports evaluation across grounded tasks [@ragbench]. Only its TechQA diagnostic subset is used here, with provider-generated adherence labels. Its unit and labeling protocol differ from NLI sentence pairs and RAGTruth span annotations. LoRA supplies parameter-efficient adaptation [@lora]; the project’s native implementation adapts attention projections. Bootstrap inference follows resampling principles [@bootstrap], with source groups retained to address within-source response dependence. Together, these sources motivate the design without substituting for direct project evidence.

# Chapter 3 — Problem Definition

## 3.1 Inputs, labels and output units

Let $q$ denote a question, $a$ an answer, and $R=(r_1,\ldots,r_J)$ the supplied references. The response label $y\in\{0,1\}$ uses 1 for hallucination. A candidate claim is an answer substring paired with original offsets, $c_i=(t_i,b_i,e_i)$, where $a[b_i:e_i]=t_i$ after the documented mapping. A claim can be uncheckable, supported, contradicted or insufficiently supported. Those explanatory states must not be conflated with the binary response label.

Evidence chunks $E_i\subseteq\operatorname{chunks}(R)$ are selected for each checkable claim. The output comprises a score $s(q,a,R)$, a binary decision where scoring is possible, claim/evidence objects and any span annotations. For an admissible input, the final decision is

$$\widehat y=\mathbf{1}\{s(q,a,R)\geq\tau\},\qquad \tau=0.502388896556772.\tag{1}$$

The implementation uses greater than or equal, so a score exactly at the threshold is positive. Missing usable evidence, resource failure or an explicit input/window limit can yield abstention or an error rather than a scored verdict. An abstention is not assigned $y=0$. Coverage is consequently a separate property from accuracy on scored responses.

## 3.2 Scope of verification

A token span marks a localized model signal, not a fully adjudicated factual statement. A claim may cover several tokens and may require several evidence fragments. The response-level fusion can also disagree with an individual claim explanation because its inputs and aggregation differ. Figure F13 preserves these distinctions. Evaluation of a response classifier does not automatically establish claim extraction accuracy, NLI evidence accuracy or span localization quality.

A supplied document may be incomplete, internally inconsistent, stale or unrelated. The system can assess the provided text but cannot guarantee its truth or completeness. This is especially important when an answer includes contextually plausible background information. The appropriate output interpretation is a model assessment of support under the stated evidence and policy, with uncertainty retained.


![](../figures/architecture/F13_distinct_output_units.png){width=6.450in}

**Figure 2 (F13). Distinct output units.** Distinct output units. Arrows denote implemented processing or artifact dependencies, not causal experimental effects. Source: wp4_1.



# Chapter 4 — Dataset and Data Engineering

## 4.1 Frozen RAGTruth cohort

The repository records 17,790 original responses. Removing 68 exact context/answer duplicates leaves 17,722 frozen responses. The outer split contains 13,525 Train, 1,504 Validation and 2,693 Test responses. Table T01 distinguishes responses, positive labels and source groups. Across all splits there are 7,664 positive and 10,058 negative response labels. These are original dataset annotations, not labels newly validated by this project.


**Table T01. Frozen response splits**

| Split | Responses | Positive | Negative | Sources |
| --- | --- | --- | --- | --- |
| test | 2693 | 943 | 1750 | 450 |
| train | 13525 | 6046 | 7479 | 2263 |
| val | 1504 | 675 | 829 | 251 |

*Source: tables/datasets/frozen_splits.csv. Full-precision values are retained in the accompanying CSV.*



![](../figures/datasets/F03_dataset_structure.png){width=6.450in}

**Figure 3 (F03). Dataset structure.** Dataset structure. Arrows denote implemented processing or artifact dependencies, not causal experimental effects. Source: wp3_4/data/response_training.parquet.



![](../figures/datasets/C01_frozen_response_splits.png){width=6.450in}

**Figure 4 (C01). Frozen response splits.** Response counts after 68 exact duplicate removals. Original labels, not project human validation. Source: wp3_4/data/response_training.parquet.



Source grouping is used to limit direct source leakage. Train is further partitioned into fit (8,189), backbone_dev (598), pilot_dev (599), calibration (1,245), threshold (1,241) and internal_holdout (1,653) responses. Their source-group counts are 1,370, 100, 100, 208, 208 and 277. The groups are disjoint within this role assignment. That design does not erase prior phase exposure, external pretraining, or semantic overlap. A documented partial overlap across the outer split includes 890 characters in one source pair; exact hashes and source IDs do not prove semantic independence.

## 4.2 Units and offset integrity

The corrected WP1 pipeline produced 143,438 candidate claims and 158,108 evidence chunks, with 132,655 checkable claims. Table T02 reports these units by split. The uncertain counts are pipeline outcomes, not human error adjudications. The absence of checkable claims without candidate evidence does not mean that all retrieved evidence is relevant or sufficient. NLI over-budget counts identify a separate limitation in legacy evaluation.


**Table T02. Original corrected WP1 extraction units**

| Split | Chunks | Claims | Checkable | Uncertain | Over budget |
| --- | --- | --- | --- | --- | --- |
| train | 121040 | 110221 | 101882 | 81781 | 28912 |
| val | 13440 | 12379 | 11423 | 9135 | 3191 |
| test | 23628 | 20838 | 19350 | 15359 | 5487 |

*Source: tables/datasets/preprocessing_units.csv. Full-precision values are retained in the accompanying CSV.*



![](../figures/datasets/F04_data_engineering_units.png){width=6.450in}

**Figure 5 (F04). Data engineering units.** Data engineering units. Arrows denote implemented processing or artifact dependencies, not causal experimental effects. Source: wp1/reports/generated/test_execution.json.



![](../figures/datasets/C03_response_length.png){width=6.450in}

**Figure 6 (C03). Response length.** Descriptive frozen-corpus distribution; logarithmic response-count axis. Source: wp3_4/data/response_training.parquet.



Original gold annotations contain 14,289 spans: 5,525 conflict and 8,764 baseless spans. Their distribution is distinct from response prevalence. Median answer word counts are 125, 126 and 120 for Train, Validation and Test; median context word counts are 318, 317 and 314. Word counts are descriptive whitespace units, not tokenizer sequence lengths. Enhanced WP3.2 segmentation produces a different claim/chunk distribution, retained separately in the chart data.

WP3.4 reconstructs span supervision against exact answer text and reference context. Train has 13,505 exact-response matches, 13,502 verified contexts and 13,482 span-valid responses; Validation has 1,502, 1,498 and 1,496; Test has 2,688, 2,693 and 2,688. Fifty-six responses are excluded from span supervision, while their response identities and labels remain available. Context, question, padding and special tokens receive ignore label −100. A positive response label is never broadcast across every answer token. Source offsets are validated against the original answer before spans are exported.

## 4.3 Auxiliary data and annotation provenance

WP2.1 used structured facts from 600 local RAGTruth sources. Of these, 480 sources generated 4,320 balanced synthetic training pairs and 120 generated 1,080 synthetic development pairs. This is local synthetic NLI adaptation, not direct training on every externally cited NLI corpus. WP3.3 genuinely acquired SNLI and used 5,100 dataset-provided human-labeled pairs, 1,700 per class. Its first RAG-derived synthetic set contained 7,091 pairs. The later programmatic silver v2 set contains 13,254 pairs: 4,993 entailment, 4,923 contradiction and 3,338 neutral. It remains silver supervision; 817 first-version cases were rejected or unvalidated, and rare unit/year transformations have very limited coverage.

VitaminC was acquired for a post-lock 300-pair diagnostic, not model fitting or selection. RAGBench TechQA contributes 314 external diagnostic responses in 157 source groups, with 131 positives and 183 negatives derived from provider adherence annotations. Exact and screened near-overlap audits found none within their documented scope; pretrained exposure and exhaustive semantic overlap remain unknown.

The separate 240-record annotation project uses explicit automated provenance. Compatibility fields named human_* do not change who performed the annotation. No new project human validation was performed, and these AI240 annotations are excluded from model training. The original RAGTruth and SNLI human labels remain genuine upstream supervision. Licensing also differs: SNLI CC-BY-SA 4.0, VitaminC CC-BY-SA 3.0 and RAGBench CC-BY 4.0 are recorded acquisition terms; these records do not constitute complete redistribution clearance for all underlying sources or model assets.

# Chapter 5 — Methodology

## 5.1 Claims and supplied evidence

The pipeline extracts candidate answer units, maintains their offsets, distinguishes checkability, and selects evidence from the supplied references. It does not retrieve the open web. Earlier WP1 work includes lexical and semantic retrieval and reciprocal-rank fusion; the controlled later retrieval diagnostic specifically compares BM25-ranked candidates with the first three original chunks. A score from a lexical ranker measures relevance rather than factual support. Figure F05 shows the extraction boundary and Figure F06 shows the evidence-to-NLI transition.


![](../figures/methodology/F05_claim_extraction.png){width=3.285in}

**Figure 7 (F05). Claim extraction.** Claim extraction. Arrows denote implemented processing or artifact dependencies, not causal experimental effects. Source: wp3_handoff/previous_work/wp2_1/src/extraction.py.



![](../figures/methodology/F06_evidence_selection.png){width=3.063in}

**Figure 8 (F06). Evidence selection.** Evidence selection. Arrows denote implemented processing or artifact dependencies, not causal experimental effects. Source: wp3_2/artifacts/test_features.parquet.



For claim $c_i$ and evidence chunk $e_j$, the mapped NLI output is a three-component vector $(p_E,p_C,p_N)_{ij}$ for entailment, contradiction and neutrality. The legacy WP3.1 risk uses the maximum of unsupportedness and weighted contradiction, then takes the maximum over assessable claims:

$$u_i=\max\left(1-\max_j p_{E,ij},\ \max_j w_{ij}p_{C,ij}\right),\qquad s_{31}=\max_{i\in\mathcal A}u_i.\tag{2}$$

Here $\mathcal A$ is the set of assessable claims. The contradiction weight is 0.75 for a grouped evidence candidate and $1/\max(1,\operatorname{rank})$ otherwise. Equation (2) describes the NLI-centered historical policy, not the current fusion threshold. The production NLI baseline threshold, approximately 0.701531, differs from the final operational threshold.

## 5.2 Specialized supervision and aggregation

The trained detector encodes a paired input consisting of question plus context and answer. Let $H=(h_1,\ldots,h_T)$ be hidden states and $A$ the answer-token mask. The response representation concatenates the sequence-start state, answer mean and answer maximum:

$$v=\left[h_{\mathrm{CLS}}\ ;\ \frac{1}{|A|}\sum_{t\in A}h_t\ ;\ \max_{t\in A}h_t\right],\qquad z_r=W_r\operatorname{Dropout}_{0.1}(v)+b_r.\tag{3}$$

The maximum is elementwise. A separate linear head maps each hidden state to two token logits, $z_t=W_t\operatorname{Dropout}_{0.1}(h_t)+b_t$. Their positive softmax output is a token risk. Overlapping windows are mapped back to original answer offsets and combined by maximum. For a token-task response score, the maximum answer-token risk is taken; for response and multitask heads the maximum response-head risk across windows is used. Token scores at least 0.5 produce candidate spans, merged across overlap or whitespace-only gaps, with original answer slices retained.

Response cross entropy is multiplied by inverse-frequency class weights $w_y=N/(2N_y)$ and averaged. Token CE ignores label −100 and uses weights $(1,\min(8,N_-/N_+))$; its weighted-mean normalization follows PyTorch cross entropy. If no valid token label is present, the token loss is zero. The task-dependent objective is

$$\mathcal L=\begin{cases}\mathcal L_r,&\text{response task},\\\mathcal L_t,&\text{token task},\\\mathcal L_r+\lambda\mathcal L_t,&\text{multitask}.\end{cases}\tag{4}$$

The final multitask run uses $\lambda=1$. The objective is divided by four for four-step gradient accumulation, then gradients are clipped to norm 1 before the optimizer update. Equations (3) and (4) follow model.py and train_detector_final.py; they are not inferred from a generic multitask architecture.

## 5.3 Final feature and fusion policy

Clean Hybrid concatenates 24 specialized detector features, 329 NLI/response/evidence features, and seven typed diagnostics into a 360-dimensional vector. The typed diagnostics encode exact entity/number/structured comparisons as features; they do not directly override the verdict. The frozen histogram gradient boosting classifier uses max_iter 100, max_leaf_nodes 7, l2_regularization 10 and random_state 20261213. Refitted logistic and small MLP families were also considered under the recorded group-based protocol.

For component score $x$, the nominal raw transform still clips at $\epsilon=10^{-7}$:

$$T(x)=\min(1-\epsilon,\max(\epsilon,x)),\qquad s=\tfrac12T(s_L)+\tfrac12T(s_H).\tag{5}$$

Here $s_L$ is Lettuce Large and $s_H$ is Clean Hybrid. There is no added calibration layer in the final policy. Although some component outputs are softmax or classifier positive-class scores, the combined value is reported as an uncalibrated fusion score. Equation (1) applies to Equation (5).

# Chapter 6 — Model Architectures

## 6.1 NLI and specialized encoders

The legacy NLI pathway combines base and large DeBERTa-family models with explicit class-label mapping and equal weights. They operate on premise–claim pairs, not on all tokens of a complete response indiscriminately. Figure F07 separates this pathway from the specialized encoders. The earlier WP2.1 adaptation trained only the final base-model layers, pooler and classification head, with 14,768,643 trainable parameters; it did not fully train a large encoder from scratch.


![](../figures/models/F07_natural_language_inference.png){width=6.401in}

**Figure 9 (F07). Natural language inference.** Natural language inference. Arrows denote implemented processing or artifact dependencies, not causal experimental effects. Source: wp3_handoff/previous_work/wp2_1/src/model.py.



![](../figures/models/F09_clean_hybrid.png){width=4.881in}

**Figure 10 (F09). Clean Hybrid.** Clean Hybrid. Arrows denote implemented processing or artifact dependencies, not causal experimental effects. Source: wp3_4/configs/policies.v1.json; wp3_4/src/truth_guardian_wp34/model.py.



Three final locally trained detectors use original masked-language-model ModernBERT-base initialization, with randomly initialized heads. The base configuration has 22 layers, hidden dimension 768, 12 attention heads, feed-forward dimension 1,152 and a native context limit of 8,192 tokens. The response detector trains the last four encoder layers, final normalization and task head. The token detector trains the encoder fully while freezing the unused head. The multitask detector uses native rank-8 LoRA on attention Wqkv and Wo projections, with frozen base weights, dropout 0.05, Kaiming-initialized A and zero-initialized B. Its low-rank contribution has scale 2, corresponding to alpha/r = 16/8.

$$W'x=Wx+2BA\operatorname{Dropout}_{0.05}(x),\quad \operatorname{rank}(BA)\leq8.\tag{6}$$

This equation describes adapted projections; it is not an additional response fusion term. The response and token head structure is shared across task variants, but the used score and trainable subsets differ.

## 6.2 Historical feature-stack models

WP3.2 selected a CatBoost response-feature classifier, with recorded depth four and learning rate 0.09375594058776107. Its source-group cross-validation F1 was 0.745353. WP3.3's cat6 fusion uses a depth-six CatBoost configuration over 369 features, including adapted NLI and verifier signals. These are historical meta-classifiers rather than the final Clean Hybrid histogram gradient boosting model. Their fitted artifacts, calibration choices and thresholds are retained in selected_meta.v1.json and selected_fusion.v1.json. A later historical Test comparison does not retroactively change the source-group development protocol or establish independence from earlier research exposure.

## 6.3 External detector and parameter accounting

Lettuce Large is an externally supplied token detector. The actual configuration has 28 encoder layers, hidden dimension 1,024, 16 attention heads and feed-forward dimension 2,624. Its recorded count is 395,833,346 parameters. Some upstream base_model metadata names a base model; the actual Large configuration is the architecture authority. The checkpoint was not newly trained during report preparation.


![](../figures/models/F10_lettuce_large.png){width=4.556in}

**Figure 11 (F10). Lettuce Large.** Lettuce Large. Arrows denote implemented processing or artifact dependencies, not causal experimental effects. Source: wp3_4/reports/lettuce_large_parameters.json.



**Table T03. Active logical neural parameter inventory**

| Component | Logical parameters | Locally trainable |
| --- | --- | --- |
| final response | 149020420 | 20,065,538 |
| final token | 149020420 | 149,015,810 |
| final multitask | 149831428 | 817,156 |
| legacy nli base | 184424451 | — |
| legacy nli large | 435064835 | — |
| lettuce large | 395833346 | 0 |

*Recorded component counts, summed as 1,463,194,900. Blank NLI training counts are not inferred. Classifiers are additional.*



The active logical neural parameter sum is 1,463,194,900 across three trained detectors, two NLI encoders and Lettuce Large. This is a sum of recorded component counts, not a fresh loading experiment, a trainable-parameter count, or a memory estimate. Shared base files and adapter-only saved weights further separate storage from logical model size. Smaller classifier and calibration artifacts are additional. The historical 768,509,706 subtotal describes an older token-plus-two-NLI runtime, not the final six-component fusion. Base-versus-Large and partial/full/LoRA distinctions are retained in the complete parameter table.

# Chapter 7 — Final Detection Framework

## 7.1 Frozen inference contract

The operational path validates the question, answer and supplied evidence, constructs paired windows, computes both fusion branches and returns a structured analysis. The final framework is illustrated in F02 and F11. The threshold is part of the frozen policy; the UI does not tune it from a submitted example. An unsuccessful scoring path yields an explicit outcome rather than a fabricated numerical decision.


![](../figures/architecture/F02_overall_architecture.png){width=5.327in}

**Figure 12 (F02). Overall architecture.** Overall architecture. Arrows denote implemented processing or artifact dependencies, not causal experimental effects. Source: wp3_6/comprehensive_evaluation.py.



![](../figures/architecture/F11_final_score_fusion.png){width=5.917in}

**Figure 13 (F11). Final score fusion.** Final score fusion. Arrows denote implemented processing or artifact dependencies, not causal experimental effects. Source: wp3_6/comprehensive_evaluation.py.



Training used a 3,072-token sequence budget. The live engine uses 4,096, below the model’s native 8,192-token limit. Long answers are split with a bounded answer budget, reference windows are sized after accounting for question and answer tokens, and overlaps preserve local context. Answer overlap is 64 tokens; reference overlap is bounded by the smaller of 128 and a quarter of its budget. At most 32 windows are permitted. Requests beyond that explicit limit are rejected; there is no silent truncation that would conceal unchecked text. All original natural training pairs fit one 3,072-token window, so long-window deployment behavior is a separate engineering concern.


![](../figures/architecture/F12_inference_windows.png){width=4.269in}

**Figure 14 (F12). Inference windows.** Inference windows. Arrows denote implemented processing or artifact dependencies, not causal experimental effects. Source: wp3_4/src/truth_guardian_wp34.



## 7.2 Explanations and user interpretation

The response fusion combines broad detector behavior and engineered evidence features. Claim explanations help a user inspect relevant references, while token spans point to answer regions with localized risk. Neither explanation type is a complete causal explanation of the ensemble, and response-level accuracy does not certify span precision. The schema preserves original text and offsets so a rendered highlight can be checked against its source rather than reconstructed from normalized text alone.

A low score means lower modeled inconsistency under the supplied evidence; it does not certify universal correctness. A high score is a review signal, not an instruction to delete every highlighted word. This distinction is essential in partially supported responses, structured tables, and responses with subtle unsupported qualifiers. The system has no verified general answer-generation or automatic correction capability. The interface’s corrected-answer area is a non-generative preview, not a separately validated correction model. Interface examples and recorded screenshots are identified separately from real inference evidence.

# Chapter 8 — Experimental Setup

## 8.1 Roles and checkpoint selection

The frozen role assignment separates fitting, backbone development, pilot development, calibration, threshold selection and internal holdout within Train. Model-specific calibration and decision thresholds were recorded before later evaluation. Common-cohort comparison intersects scored sample IDs; it never replaces missing scores with negative predictions. Prior work and externally fitted checkpoints still limit independence, even when the immediate role assignment is source-disjoint.

Final training configurations are summarized in T04. AdamW uses weight decay 0.01 and foreach=False, micro-batch one and gradient accumulation four. Seed 20261213 controls sampling. Encoder learning rates are 2e-5, 1e-5 and 2e-4 for response partial, token full and multitask LoRA; task heads receive five times the encoder rate. The learning rate warms up over 10% of target updates and then decays linearly. CUDA autocast uses bfloat16 with FP32 parameters and no GradScaler; gradient checkpointing limits memory.


**Table T04. Completed final training runs**

| Run | Adaptation | Encoder LR | Fit rows | Updates | Target |
| --- | --- | --- | --- | --- | --- |
| final response | partial | 2.000e-05 | 8189 | 2400 | 4095 |
| final token | full | 1.000e-05 | 8158 | 2050 | 4079 |
| final multitask | lora | 0.000200 | 8189 | 2200 | 4095 |

*Source: per-run config.json and complete.json; seed 20261213, micro-batch 1, effective batch 4, maximum 3,072 tokens. LR values are rounded here; exact scientific notation is in CSV.*



The maximum schedule is two epochs, giving 4,095, 4,079 and 4,095 optimizer updates. Actual completed updates are 2,400, 2,050 and 2,200 after six non-improving checkpoint checks, subject to the minimum-epoch gate. The obsolete stored command argument steps=200 does not describe these completed schedules. Each validation check uses the first 180 hash-selected backbone_dev windows. All tasks, including token, select the checkpoint by response-level F1 at 0.5; for the token task that response score is maximum token risk. Best recorded development values are 0.793296, 0.804469 and 0.778378. These are window-level checkpoint diagnostics, not the common Test estimates.

## 8.2 Environment and protocol boundaries

The release environment uses Python 3.12.9, PyTorch 2.6.0+cu124, Transformers 4.48.3 and scikit-learn 1.7.2. The recorded deployment host runs Windows 11 Home 10.0.26300, an Intel i5-13420H with 12 logical processors, 16 GB RAM and an RTX 4050 Laptop GPU with 6,141 MiB reported memory and driver 621.24. Historical training configurations and completion files are the authority for research runs; a later release dependency lock does not retroactively describe every earlier invocation.

Report production used saved predictions, configs and logs. No new model fitting, threshold search, scientific inference campaign or expensive experiment was launched. Metric recomputation and bootstrap replay are analysis of recorded outputs. Where a completion file records seconds_this_invocation, that value is not interpreted as total time across resumed training. The exact software and protocol scopes remain in the supplementary run ledger.

# Chapter 9 — Evaluation Metrics

## 9.1 Threshold-dependent measures

The positive class is hallucination. Let TP, FP, TN and FN count response-level outcomes at the stated threshold, with $N=TP+FP+TN+FN$. Precision measures how often a positive prediction matches the benchmark label; recall measures how often a labeled hallucination is detected. Their harmonic mean emphasizes the positive class:

$$P=\frac{TP}{TP+FP},\quad R=\frac{TP}{TP+FN},\quad F_1=\frac{2TP}{2TP+FP+FN}.\tag{7}$$

The implementation uses zero_division=0 for undefined denominators. Accuracy and balanced accuracy answer different questions:

$$\mathrm{Acc}=\frac{TP+TN}{N},\quad \mathrm{Spec}=\frac{TN}{TN+FP},\quad \mathrm{BA}=\frac{R+\mathrm{Spec}}2.\tag{8}$$

$$\mathrm{FPR}=\frac{FP}{FP+TN},\quad \mathrm{FNR}=\frac{FN}{FN+TP},\quad \mathrm{MacroF1}=\tfrac12(F_{1,+}+F_{1,-}).\tag{9}$$

Hallucination F1 is not accuracy or macro F1. The underlying negative prevalence makes accuracy alone insufficient. FPR quantifies unnecessary review burden and FNR quantifies missed labeled hallucinations; neither is a direct safety or monetary cost estimate. Coverage is $N_{\mathrm{scored}}/N_{\mathrm{assigned}}$ and should accompany conditional scored metrics.

## 9.2 Ranking and score diagnostics

AUROC measures the probability that a randomly selected positive is ranked above a negative, with half credit for ties:

$$\mathrm{AUROC}=\Pr(s^+>s^-)+\tfrac12\Pr(s^+=s^-).\tag{10}$$

Average precision is the recall-increment-weighted precision sum over score cutoffs:

$$\mathrm{AP}=\sum_k(R_k-R_{k-1})P_k.\tag{11}$$

AP differs from trapezoidal area under the precision–recall curve. Both are retained distinctly in the machine-readable comparison. AUROC and AP summarize rankings across thresholds; they do not choose the final deployment threshold or establish calibration. Brier score, log loss and ten-bin expected calibration error appear in historical tables as numerical score diagnostics. For a score not validated as a probability, these are not evidence that a confidence percentage has a reliable probabilistic meaning.

The source-bootstrap interval in Chapter 13 quantifies conditional sampling variation of paired model differences. It is not a per-answer uncertainty estimate. Response classification, NLI pair accuracy, token micro-F1 and source-level grouping all have different units, so they are not pooled into one headline metric.

# Chapter 10 — Experimental Results

## 10.1 Compatible common-cohort comparison

The full prediction artifact contains 79,025 model/population rows. Recalculation reproduces all 53 aggregate rows to numerical tolerance 1e-10. The common cohorts contain 1,636 internal-holdout responses, 1,487 Validation responses, 2,672 Test responses and 314 external responses. Assigned counts are 1,653, 1,504, 2,693 and 314. On Test all 21 excluded responses carry negative benchmark labels. The common cohort therefore has 943 positives and 1,729 negatives; its coverage is approximately 99.22%. Missing responses are not silently treated as correct negatives.

Table T05 compares the six main families under their own frozen thresholds on exactly the same Test response IDs. The historical label is deliberate: this benchmark has been used across research phases, and external RAGTruth fitting affects the final model. It is useful for describing the project’s observed progression but not an unbiased estimate of unseen deployment performance.


**Table T05. Principal historical common-Test comparison**

| Model | Precision | Recall | F1 | AUROC |
| --- | --- | --- | --- | --- |
| wp31 | 0.579851 | 0.823966 | 0.680683 | 0.805735 |
| wp32 | 0.652766 | 0.813362 | 0.724268 | 0.871037 |
| wp33 | 0.546482 | 0.922587 | 0.686391 | 0.872073 |
| clean hybrid | 0.682597 | 0.802757 | 0.737817 | 0.875774 |
| lettuce large | 0.795604 | 0.767762 | 0.781436 | 0.904193 |
| equal weight fusion | 0.786667 | 0.813362 | 0.799791 | 0.918176 |

*n=2,672 shared scored responses; positive hallucination; own frozen thresholds; historical exposure applies.*



![](../figures/results/C08_historical_test_f1_comparison.png){width=6.450in}

**Figure 15 (C08). Historical Test F1 comparison.** Same 2,672 responses. Final fusion is not an independent unbiased test estimate. Source: wp3_6/WP3_6_MODEL_COMPARISON.csv.



![](../figures/results/C10_roc_curves.png){width=5.582in}

**Figure 16 (C10). ROC curves.** Saved scores on common Test n=2,672; AUROC and average precision are distinct summaries. Source: wp3_4/predictions/all_policy_evaluation.parquet.



![](../figures/results/C11_precision_recall_curves.png){width=5.580in}

**Figure 17 (C11). Precision recall curves.** Saved scores on common Test n=2,672; AUROC and average precision are distinct summaries. Source: wp3_4/predictions/all_policy_evaluation.parquet.



WP3.1 favors recall over precision. WP3.2 improves positive-class F1 while preserving a similar recall level. WP3.3 increases recall further but introduces more false positives at its frozen operating point. Clean Hybrid improves F1 over these earlier stages. Lettuce Large has stronger precision and ranking quality than Clean Hybrid on this cohort, while the final fusion attains the highest F1 and AUROC among these six principal systems. It does not maximize every metric.

## 10.2 Final operating point

The final matrix contains TN 1,521, FP 208, FN 176 and TP 767. Thus 384 of 2,672 scored responses disagree with the benchmark label. Accuracy is 0.8562874251, balanced accuracy 0.8465304300, precision 0.7866666667, recall 0.8133616119, F1 0.7997914494, macro F1 0.8438536932, AUROC 0.9181764265 and AP 0.8772877321. Specificity is 0.8796992481, FPR 0.1203007519 and FNR 0.1866383881. Table T06 provides the full operating-point values.


**Table T06. Final frozen operating point**

| Metric | Value |
| --- | --- |
| n | 2,672 |
| accuracy | 0.856287 |
| balanced accuracy | 0.846530 |
| precision | 0.786667 |
| recall | 0.813362 |
| f1 | 0.799791 |
| macro f1 | 0.843854 |
| auroc | 0.918176 |
| average precision | 0.877288 |
| tn | 1,521 |
| fp | 208 |
| fn | 176 |
| tp | 767 |
| specificity | 0.879699 |

*Common historical Test; threshold 0.502388896556772, greater than or equal. Matrix entries are response counts.*



![](../figures/results/C13_final_fusion_confusion_matrix.png){width=4.523in}

**Figure 18 (C13). Final fusion confusion matrix.** TN=1,521, FP=208, FN=176, TP=767; n=2,672. Source: wp3_6/WP3_6_MODEL_COMPARISON.csv.



![](../figures/results/C14_fusion_score_distribution.png){width=6.450in}

**Figure 19 (C14). Fusion score distribution.** Score overlap makes some false positives and false negatives unavoidable at this operating point. Source: wp3_4/predictions/all_policy_evaluation.parquet.



These figures are neither span accuracy nor a direct estimate of the probability of factual correctness. The distributions overlap substantially around the threshold. Confusion matrices for all six systems and full metric tables for fourteen Test families are supplied in the supplement, including response, token, multitask, base detector and refitted feature alternatives. They retain the same positive class and scored intersection.

# Chapter 11 — Comparative Analysis

## 11.1 Effect sizes and trade-offs

The fusion improves hallucination F1 over WP3.1 by 0.119108, or 11.91 percentage points. Dividing by the WP3.1 F1 gives about 17.50% relative improvement. The improvement over Clean Hybrid is 0.061975, or 6.20 points; over Lettuce Large it is 0.018356, or 1.84 points. Absolute differences and relative percentages have different denominators and are reported separately. Pairing predictions on the same IDs makes these contrasts more interpretable than comparing incompatible phase summaries.

Lettuce Large alone has precision approximately 0.795604, higher than fusion’s 0.786667, while fusion increases recall from approximately 0.767762 to 0.813362. Averaging the branch scores therefore trades a small loss in precision for a larger recall gain at the recorded thresholds. The 75%-Lettuce alternative has still higher precision and accuracy than the selected equal blend, but lower recall and slightly lower F1. The equal blend reflects the approved policy and chosen operating trade-off; the report does not reselect it from Test curves.

## 11.2 Earlier and external diagnostics

WP2.1’s local synthetic adaptation improved pilot macro F1 from approximately 0.6173 to 0.6747, while a post-hoc cross-entropy diagnostic worsened from approximately 1.3504 to 1.777. The very low synthetic development loss did not establish broad calibration. WP3.2’s MiniCheck pilot used 144 Train responses in 24 source groups. Mean grouped F1 was 0.746032; the gain interval included zero, and a half-weight complement degraded the recorded metric. Expansion was not adopted. These are scoped negative findings, not omitted successes.

The post-lock VitaminC diagnostic used 300 NLI pairs, 100 per class. The original NLI macro F1 was 0.718279 and the adapted version 0.686068. This does not demonstrate a universal adaptation benefit; it indicates a transfer limitation on that diagnostic. It also cannot be compared directly with response-level hallucination F1. Figure C24 reports the external TechQA results separately. Provider-generated labels and small, domain-specific coverage restrict their interpretation.


![](../figures/results/C24_external_domain_diagnostic.png){width=6.450in}

**Figure 20 (C24). External domain diagnostic.** RAGBench TechQA n=314 with provider-generated adherence labels; not independent human validation. Source: wp3_4/reports/external_eval_acquisition.json.



WP3.4’s stage-specific selection initially favored a clean token candidate. Later WP3.5–3.6 analysis promoted the current equal-weight fusion. The decisions answer different stage questions; the final operational selection supersedes the older runtime without erasing its recorded evidence. External checkpoints can bring useful specialization while also importing benchmark exposure, license obligations and uncertain pretraining provenance.

# Chapter 12 — Ablation Studies

## 12.1 Input and retrieval diagnostics

The input-withholding study evaluates response, token and multitask models on the same 60 hash-selected pilot_dev responses at a fixed threshold of 0.5. Removing the question has model-dependent effects. Replacing the reference with a withholding placeholder sharply reduces token and multitask specificity: each predicts 32 of 33 negatives as positive and obtains F1 approximately 0.611765. The response head reacts differently. The experiment demonstrates sensitivity under this controlled input modification; it does not quantify the behavior of real missing evidence, which the live application handles through abstention.


![](../figures/ablations/C17_input_withholding_diagnostic.png){width=6.450in}

**Figure 21 (C17). Input withholding diagnostic.** Same 60 pilot_dev responses; altered inputs are not a missing-evidence runtime test. Source: wp3_4/reports/input_ablations.json.



**Table T07. Controlled retrieval diagnostic**

| Evidence condition | Responses | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| query ranked | 60 | 0.964286 | 1 | 0.981818 |
| without retrieval ranker | 60 | 0.727273 | 0.888889 | 0.800000 |

*Same 60 pilot_dev responses; fixed Clean Hybrid classifier, calibration and threshold; 1,788 new NLI pairs. No human relevance assessment.*



A retrieval diagnostic fixes the Clean Hybrid classifier, calibration and threshold while changing candidate evidence selection. BM25-ranked evidence yields F1 0.981818 versus 0.800000 for the first three original chunks on the same 60 responses, with 1,788 new NLI pairs recorded. The result supports the importance of candidate evidence in this narrow pilot. It is not a general estimate of retrieval accuracy, a human relevance assessment or a full-scale Test effect.

## 12.2 Refitted families and fusion alternatives

The no_nli, nli_only and no_numeric variants are separately refitted families under source-grouped development procedures. Their historical Test metrics are shown in C18. Because classifiers and thresholds differ, the gaps do not identify a causal contribution of one frozen feature subset. They show the practical performance of alternative fitted pipelines. A pure removal study would hold all other choices fixed and require a separately designed protocol.


![](../figures/ablations/C18_refitted_family_comparisons.png){width=6.450in}

**Figure 22 (C18). Refitted family comparisons.** Families were refitted and thresholded; these are not causal single-feature removal estimates. Source: wp3_6/WP3_6_MODEL_COMPARISON.csv.



![](../figures/ablations/C19_recorded_blend_alternatives.png){width=6.450in}

**Figure 23 (C19). Recorded blend alternatives.** Each blend uses its own recorded frozen threshold; historical cohort n=2,672. Source: wp3_5/model_comparison.csv.



The recorded fusion alternatives use 25%, 50% and 75% Lettuce contributions with their own recorded thresholds. Historical Test F1 values are 0.765916, 0.799791 and 0.796460. These are not a constant-threshold weight sweep. Likewise, C15 is a retrospective visualization of saved scores; it is not a new threshold-selection experiment. Controlled lambda and hard-loss-weight training variants remain in the twelve-run ledger and original ablation reports. No new training was conducted to populate this chapter, and untested interactions are not presented as measured effects.

# Chapter 13 — Statistical Analysis

## 13.1 Paired source-cluster bootstrap

Responses sharing a source are dependent. The saved analysis therefore samples the 450 common-Test source groups with replacement, concatenates all responses in sampled groups, and computes a paired model difference for each replicate. There are 2,000 replicates, with seed 20261215 reinitialized for each comparison. The percentile interval is

$$\mathrm{CI}_{.95}(\Delta M)=\left[Q_{.025}(\Delta M^{*(b)}),\ Q_{.975}(\Delta M^{*(b)})\right]_{b=1}^{2000}.\tag{12}$$

Both models use the same resampled rows in each replicate. The statistic is computed after concatenation, rather than averaging per-source F1 values. This retains the original response-weighted metric within the source-resampling design. All six F1 and AUROC interval pairs were replayed against saved predictions and matched the original numerical values to 1e-12.


**Table T08. Paired source-bootstrap F1 intervals**

| Comparator | 95% lower | 95% upper | McNemar p |
| --- | --- | --- | --- |
| wp31 | 0.097525 | 0.140561 | 1.100e-44 |
| wp32 | 0.055731 | 0.095148 | 8.821e-22 |
| wp33 | 0.095125 | 0.132651 | 2.965e-59 |
| clean hybrid | 0.045290 | 0.079193 | 2.377e-17 |
| lettuce large | 0.004821 | 0.032609 | 0.145531 |
| exposed hybrid | 0.011235 | 0.040515 | 0.135133 |

*2,000 replicates, 450 source groups, seed 20261215. Pointwise intervals. McNemar p-values are response-level descriptive tests and ignore source dependence; exact values in CSV.*



![](../figures/statistics/C20_paired_source_bootstrap_intervals.png){width=6.450in}

**Figure 24 (C20). Paired source bootstrap intervals.** 95% pointwise percentile intervals; 2,000 replicates, 450 source groups; dots are paired point estimates. Source: wp3_6/comprehensive_evaluation.py.



For F1, the fusion-minus-WP3.1 interval is [0.097525, 0.140561]. Against Clean Hybrid it is [0.045290, 0.079193], and against Lettuce Large [0.004821, 0.032609]. The fusion-minus-Lettuce AUROC interval is [0.007006, 0.020788]. Within this conditional historical analysis, these pointwise intervals favor the fusion on those metrics. They do not account for the original search process, training seeds, external checkpoint selection, dataset-label uncertainty or benchmark exposure.

## 13.2 Hypothesis tests and uncertainty scope

The original analysis also records exact response-level McNemar tests of paired correctness. Against Lettuce Large, 84 responses are wrong only for fusion and 105 only for the comparator; the exact p-value is approximately 0.145531. This does not reject equal accuracy at a conventional 0.05 threshold. It is consistent with a positive F1 difference because accuracy and F1 are different statistics.

McNemar treats response pairs as independent and does not correct for shared-source dependence here, so its values are descriptive. Six comparisons introduce multiplicity: a simple Bonferroni reference level is 0.05/6 = 0.00833. The reported bootstrap intervals are pointwise, not simultaneous multiplicity-adjusted intervals. A positive interval should not be summarized as universal statistical superiority. No statistical procedure can turn an exposure-affected benchmark into an independent test set; a new locked, appropriately labeled evaluation would be needed for that claim.

# Chapter 14 — Error Analysis

## 14.1 Observed errors and proximity

The final common-Test errors comprise 208 false positives and 176 false negatives. The proximity table orders genuine errors by absolute distance from the frozen threshold. Response 9078 is a false positive with score 0.5026628628, only 0.000274 above the threshold. Its structured-reference restaurant summary carries a negative benchmark label and no gold spans. Inspection shows support spread across attributes and several reviews. Fragmented evidence and aggregation are plausible contributors, but the saved prediction alone does not establish a causal mechanism.

Response 2738 is a summarization false positive at 0.5030638347 with no gold spans. Its reference contains a long event narrative and attributed statements. This case illustrates a close decision on a response the benchmark regards as non-hallucinated. The report retains that benchmark disagreement without re-labeling it from model confidence. These paraphrases identify the evidence type without reproducing restricted source passages.

Response 11289 is a false negative at 0.4989080169. The original gold annotation marks a subtle unsupported location-centrality phrase at answer offsets [0,38), while much of the rest of the answer aligns with structured attributes and reviews. A small unsupported qualifier embedded in an otherwise supported response is an observed failure pattern. Dilution by broadly supported content is a hypothesis; demonstrating it would require controlled counterfactual evaluation.

## 14.2 Evidence, spans and operational examples

False positives can arise from interpreting paraphrases or distributed support too conservatively; false negatives can arise from subtle additions, numerical relations or missed evidence conflicts. These are plausible categories grounded in the architecture and inspected examples, not an exhaustive manual taxonomy of all 384 errors. Task/generator subgroup CSV files provide descriptive metrics, but sample sizes, original labels and exposure remain relevant. No new human adjudication was conducted.

The recorded Zeran synthetic fixture remains a known false positive, with approximately 0.524896 on CPU and 0.524889 on CUDA. It is an engineering fixture, not a natural benchmark example or evidence of prevalence. Contradiction fixtures and missing-evidence cases likewise test behavior rather than population accuracy. Unicode span tests check that offsets survive Python-to-JavaScript conversion; they do not establish semantic span quality. Long answers and multiple references increase evidence-selection and aggregation demands, while the maximum-over-token/window policy can amplify isolated high scores. These risks motivate careful display and coverage accounting.

# Chapter 15 — Software and System Architecture

## 15.1 Application boundary

The existing Next.js/React frontend communicates with a FastAPI backend through a constrained Next.js server proxy. The service validates requests, initializes the frozen model service once, and routes work to a persistent inference worker. Loopback defaults are port 3000 for the frontend and 8766 for the backend. A single worker and a queue allowing two waiting jobs bound concurrent model work. Health, readiness and model metadata endpoints separate process liveness from asset readiness and model identity. The analysis HTTP request awaits an internal future and returns the structured result or a documented error. The backend watches for client disconnection; it does not expose a polling job-status API.


![](../figures/system/F14_frontend_and_backend.png){width=4.708in}

**Figure 25 (F14). Frontend and backend.** Frontend and backend. Arrows denote implemented processing or artifact dependencies, not causal experimental effects. Source: wp4_6.



![](../figures/system/F16_request_sequence.png){width=5.712in}

**Figure 26 (F16). Request sequence.** Request sequence. Arrows denote implemented processing or artifact dependencies, not causal experimental effects. Source: wp4_1/src/truth_guardian_service/app.py; Truth-Guardian-Frontend/lib/proxy.mjs.



Question, answer and reference text pass through schema and size validation before inference. Claims and evidence retain identifiers, and spans retain original offsets. The frontend adapter converts Python code-point offsets to JavaScript UTF-16 indexing for accurate highlights, including supplementary-plane characters. A rendered highlight must correspond to the same original answer slice; normalization must not silently shift its location. Missing references trigger a transparent non-scored outcome rather than a plausible-looking verdict.

## 15.2 Security, privacy and limitations

The local threat scope includes restricted hosts/origins, a constrained proxy, sanitized errors and logs, bounded input/work, and memory-only result state. No analytics or external model API is required for prepared inference. These are implemented controls, not a full operating-system sandbox or a guarantee against every local adversary. Native inference cannot always be safely interrupted on demand, and resource exhaustion can terminate execution despite queue limits.

Prepared offline runtime behavior differs from offline installation. Dependencies and lawful pinned model assets must already be present. Swagger’s default documentation assets may require a CDN; an offline runtime check is not a claim that every auxiliary documentation page is self-contained. External retrieval, answer generation and general automatic correction are not verified release features. Recorded interface examples are identified as illustrative, and live-result screenshots are identified as genuine engineering fixtures.


![](../figures/screenshots/S03.png){width=4.890in}

**Figure 27 (S03). CPU live result.** Recorded genuine engineering inference; not benchmark evidence. Source: wp4_6/screenshots/live-cpu-result.png.



![](../figures/screenshots/S04.png){width=6.450in}

**Figure 28 (S04). CPU evidence display.** Recorded genuine engineering evidence display. Source: wp4_6/screenshots/live-cpu-sources.png.



# Chapter 16 — Computational Performance

## 16.1 Matched campaign

The WP4.4–4.5 measurements separate initialization, first browser request, warm short requests and larger fixtures. CPU startup is 13.18528 s and CUDA startup 15.39805 s. First browser/API requests are 13.18126 s and 18.78801 s. Warm short medians over six requests are 0.812383 s on CPU and 2.151444 s on CUDA, with ranges 0.715498–0.983816 and 1.883778–3.082031 s. These small repeated-fixture measurements do not establish general throughput or population latency percentiles.


**Table T09. Matched WP4.4–4.5 latency campaign**

| Measurement | CPU (s) | CUDA (s) |
| --- | --- | --- |
| startup seconds | 13.185280 | 15.398054 |
| first browser api seconds | 13.181263 | 18.788007 |
| warm median seconds | 0.812383 | 2.151444 |
| medium evidence seconds | 4.673446 | 2.003391 |
| long evidence seconds | 48.179137 | 3.061522 |
| long response seconds | 6.778508 | 2.653046 |
| multiple references seconds | 1.349137 | 1.956202 |

*Single recorded host; warm short median n=6. Different rows are different fixtures, not repeated estimates of the same population.*



![](../figures/performance/C21_matched_local_latency_measurements.png){width=6.450in}

**Figure 29 (C21). Matched local latency measurements.** WP4.4–4.5 single-host campaign. Startup, warm requests and length fixtures are distinct measurements. Source: wp4_4_5.



Medium-evidence latency is 4.673446 s CPU versus 2.003391 s CUDA. The approximately 13,950-character long-evidence fixture takes 48.179137 s CPU versus 3.061522 s CUDA. Long-response and multiple-reference fixtures are also reported separately. CUDA’s advantage grows for these larger workloads, while CPU is faster for the short fixture. Transfer/setup overhead is a plausible explanation consistent with earlier profiling, but the campaign does not isolate a causal decomposition of that difference.

Peak backend RSS is 6.389 GB on CPU and 7.178 GB on CUDA, using decimal GB. CUDA peak allocated VRAM is 2.572 GB and reserved VRAM 2.739 GB. These are allocator/process measurements with distinct scopes, not the logical model count or whole-system committed memory. The host’s 16 GB RAM and 6 GB-class GPU require headroom for the OS, frontend and caches. Prior memory failures remain documented.


![](../figures/performance/C22_recorded_runtime_memory.png){width=6.450in}

**Figure 30 (C22). Recorded runtime memory.** RSS and CUDA allocation are different measures; not logical parameter counts. Source: wp4_4_5.



## 16.2 Separate campaigns and numerical parity

A later WP4.6 isolated long-evidence fixture records 88.546765 s CPU and 3.955628 s CUDA. Figure C23 is explicitly separate from the matched campaign because host paging and runtime conditions differ. Pooling them would create a misleading estimate. CPU/CUDA numerical identity is also not guaranteed: CPU uses FP32, whereas CUDA paths have model-specific precision behavior. Fresh ModernBERT parameters use FP32 with bfloat16 autocast; the large NLI path can use FP16 parameters/native precision.

The frozen reference scores are 0.4148686870514665 CPU and 0.40605003084533553 CUDA. Historical WP4.4 comparisons include 13 scored fixture pairs with decision agreement and maximum score delta 0.0088186562. WP4.6’s seven scored pairs overlap that earlier scope and must not be added as twenty independent tests. Agreement away from a threshold does not guarantee agreement for every near-threshold input. Demonstrations should use lawful verified assets, sufficient memory/disk headroom and a genuine warm-up on the actual device.

# Chapter 17 — Engineering Quality and Reproducibility

## 17.1 Frozen release evidence

The engineering release is main commit cfe9415fb6cfac369f32058f503f98a30f04b245 with local annotated tag v1.0.0-competition. The approved release ZIP is 550,685 bytes and SHA256 42ecb2bc47d3a5991f2d96a85a6e0b74f793ba9cbaa210705bfaa3f3f67743c3. It packages the application, not the full model corpus or a turnkey offline installer. The recorded release checks cover 25 checksums, 176 runtime asset hashes and three recovery-checkpoint hashes. Checkpoints and historical research assets remain preserved outside this report package.


![](../figures/system/F15_local_runtime_deployment.png){width=6.450in}

**Figure 31 (F15). Local runtime deployment.** Local runtime deployment. Arrows denote implemented processing or artifact dependencies, not causal experimental effects. Source: wp4_6/SHA256SUMS.txt.



The release acceptance campaign records 129 unit/regression tests, comprising 122 plus seven later tests, and 19 mocked browser checks. Eight genuine browser fixtures per device include seven scored cases and one missing-evidence case. Closeout added a fresh 88-test targeted run across backend, frontend, hardening and release scopes; it overlaps prior campaigns. These counts are not summed as unique tests. Screenshot comparison found seven of eight pairs pixel-identical while an activity background differed; this is a scoped visual result, not a claim of universal interface identity.

## 17.2 Reproduction levels and preservation

Reproducing the report requires reading existing prediction/configuration files and rerunning the supplied extraction, metric, bootstrap and plotting scripts. It does not require retraining. Reproducing model inference additionally requires the exact pinned lawful model artifacts and isolated runtime. Reproducing training requires the original datasets, role manifests, checkpoints, seeds and historical environment evidence, with the usual hardware nondeterminism caveats. These are different levels of reproducibility.

This phase writes only beneath wp5_1_2. It does not alter scientific weights, thresholds, application code, frontend, release ZIP, branches or tags. It records source paths and hashes rather than copying large datasets and environments. Source hash inventories support later drift detection; they are not a license to distribute the repository. The final verification receipt separately records current Git state, release checksum status and frozen-asset comparisons so a report can be audited without modifying the protected release.

# Chapter 18 — Research Contributions and Innovations

## 18.1 Scientific and methodological contribution

The project assembles a practical evidence-relative detector whose behavior is traceable across claims, selected evidence, NLI features, specialized token/response signals and final response decisions. Its scientific value lies in the documented comparison and interpretation of those components under a common historical cohort. The paired source-bootstrap replay, explicit coverage accounting and preservation of negative findings make that comparison assessable. A positive result is bounded by its protocol rather than expanded into a universal reliability claim.

The data methodology separates response labels from span labels and rejects invalid span supervision without discarding response identities indiscriminately. The 360-feature schema combines learned and typed signals without a hidden rule-based verdict override. Partial tuning, full tuning and native LoRA are recorded as distinct training regimes. The report resolves differences between earlier selection decisions and the final frozen fusion instead of flattening the research history into a single invented experiment.

## 18.2 Engineering and practical contribution

The application integrates a bounded local inference service with an existing user interface, original-offset span display, explicit device choice, readiness diagnostics and asset verification. Release packaging and recovery preservation make the demonstration inspectable. These are engineering contributions, not evidence that every user input will be correctly judged or that the system is ready for unrestricted deployment.

The project builds on substantial third-party research, data, model checkpoints and software. Credit for upstream architectures remains with their authors. Available attribution explicitly distinguishes original WP1 implementation from later AI assistance. No globally novel architecture or state-of-the-art result is claimed. The strongest defensible contribution is the combination of implemented analysis, measured historical behavior, operational integration and a reproducible account of limitations.

# Chapter 19 — Practical Applications

A document-grounded educational assistant could use the score and evidence display to flag answer passages for teacher or student review. A research assistant could compare a generated summary with the supplied papers, provided citations and references are complete and appropriately licensed. An enterprise knowledge workflow could use local execution when its material must remain on a prepared workstation. These are potential applications; the repository establishes a local demonstration rather than validated institutional deployment.

A RAG pipeline could place the detector after generation as a review signal. The generating system would still need to supply the evidence actually used and preserve document versions. A high score could route a response for review or regeneration in a separately designed workflow, but Truth Guardian does not itself implement a universally validated regeneration policy. An AI-generated report review tool could exploit claim and span displays, while accounting for the possibility that its own extraction omits a critical compound claim.

The reference boundary should remain visible to users. Supplying irrelevant or incomplete evidence can make a correct external statement look unsupported, and a misleading reference can make an inaccurate statement appear grounded. The detector is therefore suitable as an assistance mechanism whose outputs are inspectable. Medical, legal, financial, emergency or other high-stakes use has not been validated; the present evidence does not support autonomous safety-critical decisions. Domain-specific performance, costs, accessibility, privacy requirements and workflow behavior would need separate assessment before real deployment.

# Chapter 20 — Discussion

## 20.1 What the results support

The common historical comparison suggests that Lettuce Large and Clean Hybrid supply useful complementary signals. The fusion’s recall gain over Lettuce alone is large enough to improve positive F1 at the selected policy, while its ranking quality also improves. The scatter of branch scores shows disagreement as well as shared behavior; this is consistent with complementarity but does not prove statistical independence of errors or identify a causal feature contribution. The refitted-family and small input diagnostics help explain sensitivity without serving as definitive component attribution.

The final choice balances observed detection and operational inspectability, rather than maximizing every metric. A threshold suitable for one review workload may be inappropriate for another. Here it remains fixed because the release is frozen. The retrospective threshold plot should help readers understand sensitivity, not justify new test-driven tuning. Calibration would require a new protocol and validation population; renaming an averaged score “confidence” would not accomplish that.

## 20.2 Evidence and computational trade-offs

Evidence selection is both a computational control and a scientific bottleneck. More windows can preserve coverage but increase latency and amplify maximum-based risk. The recorded retrieval pilot shows that candidate ordering can materially change downstream outcomes. It does not resolve semantic retrieval quality, source contradictions or missing references. Claim-level transparency helps users investigate a verdict, while the final decision still depends on features beyond any one displayed claim.

Deployment findings also depend on input shape. The CPU short-fixture advantage and CUDA long-fixture advantage argue against a single device-speed headline. Persistent models reduce repeated startup cost but consume substantial RAM, and memory limits remain operational constraints. Scientific performance, engineering correctness and competition readiness are related but separate: checksum agreement confirms artifact identity, tests confirm scoped behavior, and neither establishes unbiased generalization or administrative acceptance.

# Chapter 21 — Limitations and Future Work

## 21.1 Scientific limitations

The most important limitation is evaluation exposure. Repeated phase-level use of RAGTruth and external detector fitting prevent the historical Test comparison from functioning as a pristine independent estimate. Source-grouped roles and bootstrap intervals address narrower issues; they do not undo that exposure. Common-cohort metrics exclude unscored responses and describe conditional coverage. Exact deduplication and screened overlap checks do not prove semantic independence or absence of pretraining overlap.

No new project human validation was performed. Original upstream human labels remain training/evaluation evidence, while AI240 labels and external provider adherence labels have different provenance. The error examples are inspected qualitative observations, not a human-adjudicated taxonomy of all errors. Silver NLI transformations can introduce label noise, and the VitaminC diagnostic warns against assuming broad transfer gains. Calibration, multilingual behavior, adversarial robustness, domain generalization and clinical or legal utility are unestablished. Response-level results do not certify every claim, source relationship or span.

## 21.2 Operational and administrative limitations

The system relies on complete and trustworthy supplied evidence. It does not verify the open world or guarantee that references are current. Long-window limits, native memory failures, device-specific precision and near-threshold sensitivity remain. Fully offline installation is not supplied; prepared assets and dependencies are required. The application ZIP excludes large model/data assets and does not settle their redistribution rights. Dataset, model, source-document and dependency notices must be reviewed before external distribution.

Team eligibility, registration, submission timing, organizer acceptance and complete participant attribution remain administrative conditions. AI assistance and external resources require transparent disclosure and participant understanding. A verified roster was unavailable and is not invented here. These conditions remain intact from the engineering closeout.

Future research could evaluate a newly locked human-reviewed dataset, repeated training seeds, calibrated decision policies, richer evidence retrieval, independent span adjudication and lower-memory architectures. Such work would require a separate protocol, lawful data and explicit evaluation separation. These are proposals, not implemented improvements or a reopening of frozen development.

# Chapter 22 — Conclusion

Truth Guardian implements evidence-relative hallucination analysis by combining claims and NLI features with specialized response and token detectors. Its frozen operational policy averages Lettuce Large and Clean Hybrid scores and applies a fixed threshold of 0.502388896556772. On the shared historical Test cohort of 2,672 scored responses, it obtains hallucination F1 0.799791 and AUROC 0.918176. Complete metric recalculation and paired source-bootstrap replay support the accuracy of those recorded results within their stated scope.

The project’s value is a traceable detector and a bounded local application with explicit provenance, offset integrity, device behavior and release verification. Its historical benchmark exposure, lack of new human validation, uncalibrated score, resource constraints and unresolved administrative/licensing conditions remain central to interpretation. The scientific handoff therefore presents a reproducible account of an implemented system, with a clear boundary between demonstrated behavior and future claims.


# Appendix A — Project evidence concordance {.unnumbered}

The full claim inventory has 85 records, each with dataset, split, model, protocol, metric, result, limits and verification status. The following locators supplement the academic bibliography; sources remain in their original repository locations.

**E054. Frozen response split.** wp3_4/data/response_training.parquet. Report sections 4. Counts are responses, not claims/chunks or annotation pairs.

**E055. Frozen response split.** wp3_4/data/response_training.parquet. Report sections 4. Counts are responses, not claims/chunks or annotation pairs.

**E056. Frozen response split.** wp3_4/data/response_training.parquet. Report sections 4. Counts are responses, not claims/chunks or annotation pairs.

**E057. Actual final training configuration.** wp3_4/models/trained/final_response/config.json; wp3_4/models/trained/final_response/complete.json. Report sections 6,8. Recorded best dev-window F1 is not Test F1; seconds_this_invocation is not whole resumed runtime.

**E058. Actual final training configuration.** wp3_4/models/trained/final_token/config.json; wp3_4/models/trained/final_token/complete.json. Report sections 6,8. Recorded best dev-window F1 is not Test F1; seconds_this_invocation is not whole resumed runtime.

**E059. Actual final training configuration.** wp3_4/models/trained/final_multitask/config.json; wp3_4/models/trained/final_multitask/complete.json. Report sections 6,8. Recorded best dev-window F1 is not Test F1; seconds_this_invocation is not whole resumed runtime.

**E060. Paired source-bootstrap comparison.** wp3_6/statistical_comparisons.json; wp3_6/comprehensive_evaluation.py. Report sections 13. Fixed models; pointwise intervals; no search or training uncertainty; response McNemar ignores source dependence.

**E061. Paired source-bootstrap comparison.** wp3_6/statistical_comparisons.json; wp3_6/comprehensive_evaluation.py. Report sections 13. Fixed models; pointwise intervals; no search or training uncertainty; response McNemar ignores source dependence.

**E062. Paired source-bootstrap comparison.** wp3_6/statistical_comparisons.json; wp3_6/comprehensive_evaluation.py. Report sections 13. Fixed models; pointwise intervals; no search or training uncertainty; response McNemar ignores source dependence.

**E063. Paired source-bootstrap comparison.** wp3_6/statistical_comparisons.json; wp3_6/comprehensive_evaluation.py. Report sections 13. Fixed models; pointwise intervals; no search or training uncertainty; response McNemar ignores source dependence.

**E064. Paired source-bootstrap comparison.** wp3_6/statistical_comparisons.json; wp3_6/comprehensive_evaluation.py. Report sections 13. Fixed models; pointwise intervals; no search or training uncertainty; response McNemar ignores source dependence.

**E065. Paired source-bootstrap comparison.** wp3_6/statistical_comparisons.json; wp3_6/comprehensive_evaluation.py. Report sections 13. Fixed models; pointwise intervals; no search or training uncertainty; response McNemar ignores source dependence.

**E066. Final operational score and threshold.** wp3_6/decision_policy.json; wp3_6/final_model_config.json. Report sections 5,7. Uncalibrated score, not a probability.

**E067. Actual response and token heads.** wp3_4/src/truth_guardian_wp34/model.py. Report sections 6. Explanation/localization and final fusion are distinct outputs.

**E068. Final training loss and schedule.** wp3_4/scripts/train_detector_final.py. Report sections 5,8. Checkpoint chosen by response F1 at 0.5 even for token task.

**E069. Data provenance and supervision.** wp3_3/reports/dataset_construction.json; wp3_3/reports/supervision_quality_v2.json. Report sections 4,8. No new project human validation; AI240 excluded from model training.

**E070. Post-lock VitaminC diagnostic.** wp3_3/reports/vitaminc_diagnostic.json. Report sections 4,11. Not a response hallucination benchmark or training source.

**E071. MiniCheck pilot.** wp3_2/reports/specialized_pilot.json. Report sections 11. Small pilot; CI of gain includes zero.

**E072. Official annotation correction study.** automated_annotation/WP3_CONSUMPTION.md. Report sections 4,17. Automated provenance; not human labels or independent human-verified generalization.

**E073. Active logical parameter sum.** wp3_4/reports/parameter_counts.json; wp3_4/reports/lettuce_large_parameters.json. Report sections 6. Logical count is not unique shared storage, memory or trainable count.

**E074. Matched performance campaign.** wp4_4_5. Report sections 16. One host; warm sample n=6; different fixture shapes.

**E075. Later separate performance fixture.** wp4_6. Report sections 16. Separate campaign; no pooling.

**E076. Release packaging and checksums.** wp4_6/SHA256SUMS.txt; engineering_closeout/local_merge_verification.json. Report sections 17. External assets not bundled; rights unresolved.

**E077. Engineering campaign accounting.** FINAL_ENGINEERING_CLOSEOUT.md. Report sections 17. Do not add overlapping test totals as unique tests.

**E078. Runtime deployment and bounded work.** wp4_6; FINAL_ENGINEERING_CLOSEOUT.md. Report sections 15. Native execution cannot be forcibly cancelled safely; memory exhaustion remains.

**E079. Exact frozen reference scores.** FINAL_ENGINEERING_CLOSEOUT.md. Report sections 16. Cross-device differences; no universal numeric identity claim.

**E080. Research exposure and independence limits.** wp3_6/completion_status.json; SCIENTIFIC_AND_PRESENTATION_HANDOFF.md. Report sections 10,20,21. No independent human-verified generalization established.

**E081. Input and retrieval diagnostics.** wp3_4/reports/input_ablations.json; wp3_4/reports/retrieval_ablation.json. Report sections 12. Not full-scale causal ablation or human evidence-relevance validation.

**E082. Administrative and licensing conditions.** FINAL_ENGINEERING_CLOSEOUT.md; wp1/docs/CONTRIBUTIONS_AND_COMPLIANCE.md. Report sections 21. Not a legal clearance or organizer approval.

**E083. Historical feature-stack configurations.** wp3_2/configs/selected_meta.v1.json; wp3_3/configs/selected_fusion.v1.json. Report sections 6. Historical meta-classifiers, distinct from final histogram gradient boosting.

**E084. Implemented HTTP request lifecycle.** wp4_1/src/truth_guardian_service/app.py; wp4_1/src/truth_guardian_service/service.py; Truth-Guardian-Frontend/lib/proxy.mjs. Report sections 15. Cancellation suppresses delivery; native inference may continue.

**E085. Approved branding copies.** wp5_1_2/verification/BRANDING_VERIFICATION.json. Report sections Front matter. Original master bytes and application unchanged; document-only integration.


# References {.unnumbered}

::: {#refs}
:::
