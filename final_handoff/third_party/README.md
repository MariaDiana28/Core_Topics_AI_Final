# Third-party code

## `mt_gender`

Upstream: `https://github.com/gabrielStanovsky/mt_gender`, commit `586292861cf2efdda2dec03c69c3408995a8b293`.

- `mt_gender/upstream/` contains the unmodified upstream license, README, and the evaluator modules needed by the Spanish evaluation path.
- `mt_gender/adapted/` contains the exact adapted modules used by our evaluation wrappers. The upstream MIT license is included.

The local adaptations are limited to the following documented changes:

1. `languages/util.py`: read modern spaCy `token.morph` and retain the old `token.tag_` fallback.
2. `languages/spacy_support.py`: map Spanish `es` to `es_core_news_sm`.
3. `load_alignments.py`: retain the Spanish predictor and fix the upstream alignment-function variable typo.
4. `evaluate.py`: retain upstream accuracy/F1 definitions and guard empty categories against division by zero.

The evaluation wrapper additionally preserves duplicate English sources by using frozen sample IDs/order rather than deduplicating on source text.

## `fast_align`

The buildable upstream source, CMake definition, Apache 2.0 license, and attribution are in `fast_align/`. The source snapshot is from commit `cab1e9aac8d3bb02ff5ae58218d8d225a039fa11`. The compiled executable is intentionally not included; build it locally with CMake and a C++ toolchain.
