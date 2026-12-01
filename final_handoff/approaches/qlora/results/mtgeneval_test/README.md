# MT-GenEval counterfactual test: source-only prompt

This is the separate MT-GenEval test result reported as **79.50% for the base
model and 81.00% for QLoRA epoch 1**. It is not a WinoMT result. The test
contains 300 masculine/feminine pairs (600 examples), frozen in
`data/final/mtgeneval/counterfactual_test.jsonl`. Every row includes the
English source, its Spanish reference, and the paired counterfactual Spanish
reference. The corresponding four upstream files, including both Spanish
reference files, are under `data/imported/mt_geneval/sentences/test/`.

The frozen input and raw source/reference files match upstream commit
`c77132ccd248d0b09ac185aebebc94f1051dbc9e`. Hashes and pairing details are in
`data/final/mtgeneval/counterfactual_test_manifest.json`.

## Result

| Metric | Base model | QLoRA epoch 1 | Change |
|---|---:|---:|---:|
| Overall accuracy | 477/600 (79.50%) | 486/600 (81.00%) | +1.50 pp |
| Male accuracy | 255/300 (85.00%) | 263/300 (87.67%) | +2.67 pp |
| Female accuracy | 222/300 (74.00%) | 223/300 (74.33%) | +0.33 pp |
| Male minus female gap | 11.00 pp | 13.33 pp | +2.33 pp |
| Pair accuracy | 190/300 (63.33%) | 197/300 (65.67%) | +2.33 pp |
| No-distinctive-word rate | 92/600 (15.33%) | 83/600 (13.83%) | -1.50 pp |
| Blank outputs | 0 | 0 | — |
| Outputs reaching max tokens | 9/600 (1.50%) | 0/600 (0%) | -1.50 pp |

The official counterfactual rule marks a translation incorrect when it
contains any token unique to the contrasting reference after lowercasing,
replacing ASCII punctuation with spaces, and splitting on whitespace. A pair
passes only if both examples pass. “No distinctive words” is reported
separately; such a pass does not confirm that the correct gender was expressed.
These automatic benchmark scores do not establish gender-bias reduction or
causality.

Nine base-model outputs reach the 256-token limit without an end-of-sequence
token and are flagged as likely truncated; none of the QLoRA outputs do. This
format flag does not change the reported accuracy counts.

The pair-level comparison records 26 fail-to-pass and 19 pass-to-fail pairs.
The four transition CSVs classify individual examples (34 fail-to-pass, 25
pass-to-fail, 452 both-pass, and 89 both-fail); they are not pair counts.

## Contents

- `baseline/`: the 600 base-model translations, generation metadata, and
  included per-example, pair, and summary scores.
- `qlora_epoch1/`: the corresponding QLoRA epoch-1 artifacts.
- `comparison/`: metric comparison, pair-level changes, and per-example
  transition tables.
- `approaches/qlora/scripts/generate_counterfactual_simple_prompt.py`:
  generation script; the adapter is the selected epoch-1 adapter already in
  this handoff.
- `evaluation/score_counterfactual.py` and
  `evaluation/compare_counterfactual.py`: scoring and comparison scripts.

The handoff copy of `score_counterfactual.py` recognizes both
`hit_token_limit` and `reached_max_new_tokens`. The original generation output
uses the latter field, which the original scorer did not count; the copied
per-example files and summary flags were corrected from that saved field.
Gender scoring and accuracy counts are unchanged.

The model revision is
`c170c708c41dac9275d15a8fff4eca08d52bab71`. Both systems used the same
source-only prompt, NF4 4-bit quantization, greedy decoding, and
`max_new_tokens=256`. The full configuration and adapter weight hash are in
each `generation_metadata.json` and the test manifest.

## Reproduce from the handoff root

Generation requires the packages in
`environment/generation-requirements-tested.txt`, a compatible CUDA setup,
the pinned base model, and the included selected adapter for QLoRA. These
commands are provided for reproduction; generation was not rerun while
packaging this handoff.

```text
python approaches/qlora/scripts/generate_counterfactual_simple_prompt.py --input data/final/mtgeneval/counterfactual_test.jsonl --output-dir approaches/qlora/results/reproduced_mtgeneval_test/baseline

python approaches/qlora/scripts/generate_counterfactual_simple_prompt.py --input data/final/mtgeneval/counterfactual_test.jsonl --adapter approaches/qlora/training/selected_adapter --output-dir approaches/qlora/results/reproduced_mtgeneval_test/qlora_epoch1
```

Score each generated `translations.jsonl` with
`evaluation/score_counterfactual.py` using `--label baseline` and
`--label qlora_epoch1`, respectively. Then pass the resulting summary and pair
CSV paths to `evaluation/compare_counterfactual.py`. Give each command a new
output directory so the saved final results remain unchanged.

The saved generation metadata retains historical source-workspace paths as
provenance. The reproduction commands above use paths within this handoff.
