# Owner publication guide

Use Truth-Guardian-GitHub-Ready-v1.0.1-competition.zip (the separately delivered owner archive). It contains files directly at the archive root, without original Git history. Do not upload the research workspace. The original Git database contains about 6.04 GiB of loose objects and internal history; it is not cleared for public publication. Nine historical temporary Git objects were observed and preserved, not deleted.

Before public publication: approve project licensing, contributor consent and included content rights. A private review repository is an option, but private hosting does not create redistribution permission. The archive excludes weights/raw data; authorized exact runtime imports remain necessary. No LICENSE file was selected on your behalf. Confirm permissions before attaching any model/data assets to a Release.

The following are owner commands only; they were not executed here. Extract to a new directory, inspect it and run scripts/validate_repository.py before initializing Git. Never run these in the original research root.

```powershell
$destination = 'D:\Projects\Truth Guardian public'
Expand-Archive -LiteralPath '.\Truth-Guardian-GitHub-Ready-v1.0.1-competition.zip' -DestinationPath $destination
Set-Location -LiteralPath $destination
Get-ChildItem -Force
python -I scripts/validate_repository.py
git init -b main
git status --short
git add -- .
git diff --cached --stat
git diff --cached --name-only
# Review all staged files and confirm rights before committing.
git commit -m 'Initial reviewed Truth Guardian v1.0.1 source distribution'
$repoUrl = 'https://github.com/<OWNER>/<REPOSITORY>.git'
# First create an empty GitHub repository with the chosen visibility.
git remote add origin $repoUrl
git push -u origin main
```

Do not initialize the GitHub repository with extra files that would conflict with the reviewed snapshot. Do not import the original research .git database. Update CITATION.cff with the eventual approved repository URL and verified contributor information. Keep private participant/contact details outside the public source.

Only after explicit release approval, review RELEASE_NOTES.md and PROPOSED_TAG_MESSAGE.txt, verify the intended commit and create the new annotated v1.0.1-competition tag. Never replace v1.0.0-competition in the original research repository.

```powershell
git status --short
git rev-parse HEAD
git tag -a v1.0.1-competition -F PROPOSED_TAG_MESSAGE.txt
git show v1.0.1-competition --stat
git push origin v1.0.1-competition
```

Create a GitHub Release from that approved tag using the prepared notes. Attach only permitted source/application/scientific/branding packages and detached checksums. No paid storage, LFS service or external artifact hosting is configured. After publication, inspect links/branding, clone to a clean directory, run lightweight checks and review actual hosted Actions results before claiming success. Verify asset checksums and test any authorized model acquisition separately. The publicly accessible upstream resources alone do not reconstruct all project-trained artifacts.

Current GitHub limits checked in [official documentation](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github): normal Git warns above 50 MiB and blocks above 100 MiB; browser uploads have a 25-MiB limit. Extract the source ZIP and push reviewed files rather than uploading the ZIP as a source file. GitHub recommends small repositories, ideally below 1 GB. This snapshot requires no LFS. See manifests/SOURCE_SHA256.json for final per-file sizes.

The separately preserved original approved branding ZIP is owner-only because its archived export script contains a personal build path. Publish only cleared selected artwork from this source snapshot; do not attach the original branding archive publicly.
