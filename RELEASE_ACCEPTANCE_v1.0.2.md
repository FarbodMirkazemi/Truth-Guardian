# v1.0.2 release verification

The owner approved the corrected K12 identity and local visual results. Browser checks cover 320, 390, 768, 1024, 1440 and 1920 px, theme-appropriate transparent assets, no header overflow/collisions, navigation and genuine result rendering. Original icon containers remain intentional.

Local acceptance: 35 frontend tests, production build, source/link validation, genuine CPU/CUDA inference, five consecutive CUDA analyses, eight zero-delta reference comparisons, offline guards and clean shutdown passed. All 176 runtime resources and 74 inference-bearing sources remain byte-identical; scientific files and results are unchanged. Expensive inference is not repeated solely for release metadata changes.

Current source integrity is recorded in manifests/SOURCE_SHA256.json (self-excluded). Exact original v1.0.1 source/brand manifests remain in manifests/history. Hosted workflow results are available under the repository Actions tab and linked from the official release. Lightweight hosted checks do not substitute for the genuine local model acceptance.

The standalone wordmark text is embedded as high-resolution raster glyphs within SVG; symbol geometry stays vector. No font files or Social Preview image are added. Existing scientific, licensing and operational limitations remain. The previously observed intermittent Windows native-shutdown timeout is not fixed by this visual patch; the final local acceptance run completed cleanly.
