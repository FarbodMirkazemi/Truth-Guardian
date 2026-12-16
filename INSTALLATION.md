# Truth Guardian v1.0.0-competition — installation

Verified platform: Windows x64, Python 3.12.9, Node.js 24.18.0, npm 11.16.0. Linux/macOS are unverified. Use a short writable extraction directory; spaces and Unicode are deliberately included in acceptance testing. Install the Microsoft Visual C++ x64 runtime if the PyTorch wheel reports a missing native DLL. CUDA requires a compatible NVIDIA driver; do not install or change drivers as part of normal startup.

1. Verify the application ZIP against SHA256SUMS.txt and extract it. Keep the directory layout intact.
2. Obtain the exact assets listed in RUNTIME_ARTIFACT_MANIFEST.json through the authorized project handoff or the pinned upstream URLs, subject to their terms. Read RUNTIME_ASSET_ACQUISITION.md. The two Peacock example JSON files must be present before the unchanged frontend production build. An application-only ZIP cannot run until these assets are prepared.
3. Ensure free disk space for 6.42 GB assets if copied, about 5.34 GB Python dependencies, 0.5 GB frontend dependencies/build, download staging and adequate Windows paging space. Prefer at least 30 GB free for fresh installation and testing. A machine with 24–32 GB RAM and adequate committed-memory headroom is preferable; the verified 16 GB laptop needed substantial paging under other applications. Local hard links avoid duplicating model bytes on the same NTFS volume. They are separate directory entries, not symlinks. Never edit linked scientific artifacts.
4. From PowerShell in the extracted folder, run the following, replacing the asset location with your approved directory. The directory must preserve manifest-relative paths.

```powershell
.\Install-TruthGuardian.ps1 -AssetSource 'D:\Approved Truth Guardian assets' -Python 'python'
```

Use `-CopyAssets` for a different volume or a filesystem without hard links, after ensuring sufficient storage. Existing incorrect files are rejected, never silently overwritten. No models are retrained or substituted.

Setup validates all 176 artifact hashes, creates an isolated `.venv` without global/user packages, installs the official hash-pinned torch 2.6.0+cu124 wheel and the targeted `locks/requirements-common.lock`, runs pip check, runs npm ci using package-lock.json and builds the existing frontend once. These operations need network access. The CUDA wheel also supports CPU execution; that is the verified CPU configuration. A separate CPU-only PyTorch binary was not tested. No system execution policy is changed. If organizational PowerShell policy blocks scripts, use an approved terminal/policy; do not disable machine security settings.

```powershell
.\Start-TruthGuardian.ps1 -Device cuda -CheckOnly
.\Start-TruthGuardian.ps1 -Device cuda -Open
# Alternative:
.\Start-TruthGuardian.ps1 -Device cpu -Open
```

Normal startup does not install dependencies or rebuild. `TG_RELEASE_PYTHON` may select another already verified isolated Python executable; the acceptance environment uses this option to avoid duplicating a second 5 GB venv. The environment is intentionally outside the extracted tree, without import inheritance. Do not copy/move a venv across machines: recreate it with setup. `-CheckOnly` checks files/sizes, Node and free ports; model initialization performs the frozen integrity checks. Run `.venv\Scripts\python.exe -I release_tools/assets.py` for all 176 SHA256 checks.

Operation after preparation is offline; fully offline installation and binary dependency redistribution are not provided. Record the pinned package versions, installed package origins and pip check after reconstruction. Online lock resolution is version-pinned; not every transitive Python wheel is hash-locked or mirrored, so registry availability is a reconstruction limitation.


## Branded distribution note

Version 1.0.1-competition preserves the frozen scientific release while adding approved K12 branding. Installation and runtime requirements above remain unchanged. See README.md and LICENSE_DECISION_REPORT.md. The project uses an All Rights Reserved policy. Third-party redistribution rights remain subject to separate clearance.
