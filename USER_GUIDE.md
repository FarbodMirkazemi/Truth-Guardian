# Using the final application

Start the release using FINAL_INSTALLATION_GUIDE.md. Open http://127.0.0.1:3000. Enter a question, enter/paste an AI response, then add supplied reference text or UTF-8 TXT files. Multiple references retain separate document identifiers. Choose Analyze response and wait for actual frozen-model inference. Read the label, raw fusion score, threshold, suspect spans and claim evidence. Open Supplied references to inspect evidence. The score is not a calibrated probability. Spans are model suspicion and can disagree with the overall decision; they are not verified factual errors. Evidence-level NLI outputs are provisional and are not causal explanations of the fusion score. Some structured evidence has field paths and null document offsets; no positions are invented.

Without evidence the system abstains; it does not invent sources. Generate answer, correction generation, external search and live agent execution are unavailable. Existing example pages include illustrative and historical recorded material, explicitly distinct from a new live result.

Analysis state is held in browser memory. Refreshing or reopening a live result URL loses it. Editing inputs invalidates a stale result. Do not put sensitive evidence into examples or screenshots. Normal logs avoid submitted text; local diagnostic files can contain implementation paths. One inference worker and two waiting positions bound resource use. Concurrent requests can return 429; retry after active work finishes. A timed-out/cancelled native inference can keep the worker busy until it finishes.

Enter q in the launcher terminal (or Ctrl+C) to request controlled shutdown. Allow up to 135 seconds for native work. Only owned processes are stopped. If a port is already occupied, startup refuses and leaves the existing process untouched. The service is loopback-only; this release has no authentication and is not approved for public hosting.


## Branded distribution note

Version 1.0.1-competition preserves the frozen scientific release while adding approved K12 branding. Installation and runtime requirements above remain unchanged. See README.md and LICENSE_DECISION_REPORT.md. The project uses an All Rights Reserved policy. Third-party redistribution rights remain subject to separate clearance.
