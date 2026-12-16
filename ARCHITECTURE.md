# Implemented architecture

The relative source layout preserves the frozen implementation's imports. Truth-Guardian-Frontend/app/api/guardian/[operation]/route.js forwards only health, ready, model and analyze to the fixed loopback backend. wp4_1/src/truth_guardian_service validates contracts and uses one persistent inference worker with two waiting jobs. POST waits on an internal future. Disconnects suppress delivery but cannot generally terminate native work.

The frozen model verifies exact policy and model manifest SHA256 trust roots before resolving resources beneath the extracted root. Wrappers in wp3_1, wp3_2, wp3_4 and wp3_handoff prepare claims/evidence, NLI features, specialized response/token signals and final score fusion. Python codepoint offsets are mapped explicitly to JavaScript UTF-16. Component explanations/localization are distinct from the fused response decision. Missing evidence is not assigned a negative label.

See wp5_1_2/figures/architecture/ for editable diagrams and the report Chapters 5–8 and 15 for mathematical and operational details. No backend scientific implementation was modified by branding.
