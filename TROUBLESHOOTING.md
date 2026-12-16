# Troubleshooting

| Symptom | Action |
|---|---|
| Missing asset or hash mismatch | Reacquire the exact manifest file from an authorized source. Do not change hashes, rebuild weights, weaken verification or substitute another model. |
| Peacock imports fail during npm build | Prepare both external example JSON files before npm ci/build. Their underlying text rights are unresolved; they are intentionally outside the ZIP. |
| Port 3000/8766 occupied | Check your own terminals and close the previous owned demo cleanly. The launcher will not terminate other software. |
| Isolated environment missing/conflicted | Recreate release .venv with the installation procedure. Do not uninstall global packages. Run pip check; use -I. |
| CUDA unavailable/OOM | Confirm driver/device availability. Stop the owned session, then explicitly restart -Device cpu if appropriate. No automatic scientific fallback is allowed. |
| Model initialization is ready but first inference fails | First inference lazily loads six neural networks. Check disk free space, Windows committed-memory headroom and local sanitized diagnostics. Readiness is not a warm-up. |
| Paging file too small / native access violation while loading | Stop only the owned demo, save work and free disk/memory by owner-approved means; retry after adequate headroom exists. Do not silently change pagefile/global settings. This host encountered this condition during release verification; see acceptance evidence. |
| 429 queue saturated | Wait for active analysis; submit once. Repeated clicks do not increase throughput. |
| 504 or client cancellation | Running PyTorch work may still occupy the sole worker. Wait before retrying or shutting down. |
| No live result after refresh | Expected memory-only behavior. Return to workspace and resubmit; no hidden persistence exists. |
| Network denied | Runtime only allows loopback application traffic. Installation/acquisition is separate. Swagger /docs uses an external CDN and is not an offline UI; use local /openapi.json or the frontend. |
| PowerShell policy prevents launch | Follow local approved policy; scripts do not change execution policy. The Python launcher can be invoked directly with the isolated interpreter. |

Runtime logs are under the extracted runtime/ directory. Review before sharing: raw troubleshooting traces can expose machine paths. Never publish research files or credentials to obtain assistance. Recovery must preserve the frozen scientific policy.


## Branded distribution note

Version 1.0.1-competition preserves the frozen scientific release while adding approved K12 branding. Installation and runtime requirements above remain unchanged. See README.md and LICENSE_DECISION_REPORT.md. The project uses an All Rights Reserved policy. Third-party redistribution rights remain subject to separate clearance.
