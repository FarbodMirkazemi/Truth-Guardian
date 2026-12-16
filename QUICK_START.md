# Quick start

Read INSTALLATION.md and secure an authorized exact runtime artifact handoff first. This source archive is not self-contained for inference.

```powershell
.\Install-TruthGuardian.ps1 -AssetSource 'D:\Approved Truth Guardian assets'
.\Start-TruthGuardian.ps1 -Device cpu -CheckOnly
.\Start-TruthGuardian.ps1 -Device cpu -Open
```

Open the loopback frontend, edit question and answer, add reference text or TXT files, and select Analyze response. Inspect the score, verdict, exact original answer and component evidence. Missing usable references yield an unscored outcome. Use `q` in the launcher terminal to stop owned services. CUDA requires explicit `-Device cuda`, compatible driver and memory headroom. No automatic CPU fallback or new model is selected. Prepared operation is offline; first-time installation needs network access.
