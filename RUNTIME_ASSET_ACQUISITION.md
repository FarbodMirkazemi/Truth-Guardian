# Runtime assets and reconstruction

The complete manifest has 176 files / 6,412,367,136 bytes. Approximately 6.412 GB is external scientific/example material; source is included separately. Six active neural instances are final_response, final_token, final_multitask, enhanced_base, enhanced_large and lettuce_large. Classifiers, adapters, transformations, tokenizers and fusion configuration are required. The unchanged frozen verifier also hashes non-selected ModernBERT-large and Lettuce-base weights plus small split/feature provenance metadata. These integrity-only dependencies cannot be removed without changing the approved trust boundary. No raw research corpus, optimizer state or training-resumption checkpoint is needed.

Each manifest entry gives a safe relative path, byte count, SHA256, purpose, archive inclusion and acquisition method. Fifty upstream snapshot files have exact pinned repository/revision URLs. Download them only during authorized preparation, preserve their notices, and verify against the manifest; do not replace them with a newer revision. Other records require the exact owner-authorized project handoff (local trained adapters/classifiers/calibration and frozen hash-lock metadata). Public upstream models cannot reconstruct these project-specific artifacts by themselves. Training is not an acquisition method for this frozen release.

Create an approved asset directory with these exact relative paths, including Truth-Guardian-Frontend/data/peacock-input.json and peacock.json. Model/config files and those dataset-derived example JSON files are excluded from the application ZIP. Some original metadata embeds legacy private paths; it is privately supplied and retained byte-for-byte for integrity, never loaded as an absolute runtime path. Do not republish it. Runtime resolves every actual resource against its own root.

For an authorized local owner, AssetSource may be the complete research root. The preparation tool verifies each source, then creates independent NTFS hard links by default; model storage is shared without an original-directory lookup. Never edit linked files. Choose explicit --copy / -CopyAssets for cross-volume transport; the copied release requires ~6.42 GB assets. The asset directory is an installation input, not a runtime dependency after successful preparation. No uncertain model/data assets ZIP or offline wheel/node_modules bundle is distributed.

Run `python -I release_tools/assets.py --source '<approved assets>'` with the release interpreter to prepare, or without --source to verify. Existing mismatches fail instead of being overwritten. See RESOURCE_LICENSE_MATRIX.csv before any external use/distribution; public availability is not permission. Owner must settle derivative-model and underlying data rights before publishing those resources.


## Branded distribution note

Version 1.0.1-competition preserves the frozen scientific release while adding approved K12 branding. Installation and runtime requirements above remain unchanged. See README.md and LICENSE_DECISION_REPORT.md. The project uses an All Rights Reserved policy. Third-party redistribution rights remain subject to separate clearance.
