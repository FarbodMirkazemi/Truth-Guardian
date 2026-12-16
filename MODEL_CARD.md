# Frozen model card

Identity: wp3.6_equal_weight_fusion. Version 1.0.1 changes branding/distribution only. Lettuce Large and Clean Hybrid each contribute 0.5 after the existing nominal raw clipping transform [1e-7, 1−1e-7]. Decision is score >= 0.502388896556772. No added calibration or silent fallback.

Clean Hybrid uses three ModernBERT-base detectors, NLI/response/evidence features and typed diagnostics, followed by histogram gradient boosting. Lettuce Large is an external token detector. The recorded logical neural component sum is 1,463,194,900, not trainable count or RAM usage. Exact learned artifacts are external and hash-pinned; project-specific derivatives require owner supply and rights clearance.

Historical common Test n=2,672/2,693: hallucination F1 0.799791449426486, AUROC 0.9181764264646444, accuracy 0.8562874251497006. Exposure and excluded response coverage prevent interpreting this as independent generalization. No new project human validation. RAGBench TechQA uses provider labels. English-focused evidence; multilingual, adversarial, rare-case and safety-critical behavior are unestablished. Scores are not calibrated probabilities. False positives/negatives remain; supplied references may be incomplete or wrong. CPU/CUDA precision may differ. All original limitations remain in the scientific report and supplement.
