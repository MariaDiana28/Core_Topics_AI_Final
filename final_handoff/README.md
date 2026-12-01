# Final handoff: WinoMT and MT-GenEval translation approaches

This package preserves the four approaches reported in the presentation and the files needed to inspect and reproduce their evaluations. Original experiment files were copied; nothing in the source workspace was moved, deleted, or edited. The handoff copy of the MT-GenEval scorer also fixes token-limit flag handling, as documented with that result.

## Approaches and dataset scope

All four scores use the same **filtered paired WinoMT subset: 3,128 examples / 1,564 pairs**. The frozen order, IDs, source text, pair rejections, and upstream revision are in `data/final/winomt/`.

- **Baseline:** pinned Mistral base model without an adapter.
- **QLoRA:** the fresh three-epoch run trained on MT-GenEval development data. Epoch 1 was selected by lowest validation cross-entropy and is the adapter used for the reported WinoMT score.
- **CoT:** the included chain-of-thought translations and their WinoMT evaluation.
- **Few-shot:** the included few-shot translations and their WinoMT evaluation.

The QLoRA model was trained using 1,920 counterfactual records (960 male/female pairs) and validated on 480 records (240 pairs) from MT-GenEval development data. The presentation includes two separate evaluations: the WinoMT results below and an MT-GenEval counterfactual test result. The MT-GenEval comparison is between the base model (79.50%) and QLoRA epoch 1 (81.00%); it uses a frozen source-only test input and is not comparable to the WinoMT percentages.

## Folder guide

- `approaches/`: each final approach has its generation inputs and results. `approaches/shared/generate_winomt.py` is our generation script for the baseline and QLoRA conditions. The CoT and Few-shot folders contain their translations, metadata, predictions, and evaluation results.
- `data/imported/`: original upstream data snapshots used by preparation and test evaluation, with revisions and SHA-256 hashes in `provenance.json`.
- `data/final/`: exact frozen WinoMT input, QLoRA train/validation JSONL, and the 600-example MT-GenEval test input with Spanish references.
- `data/prepare_winomt_sample.py` and `approaches/qlora/scripts/`: our preparation, training, and MT-GenEval generation code.
- `evaluation/`: our WinoMT wrappers, MT-GenEval counterfactual scorer/comparator, and tested evaluation requirements.
- `approaches/qlora/results/mtgeneval_test/`: both systems' MT-GenEval test translations, scores, and comparison files.
- `third_party/`: separated upstream `mt_gender` source, the adapted evaluator source actually used, `fast_align` source, licenses, and adaptation notes.
- `environment/`: tested generation and training package versions. The training file is the captured environment requirements, not a minimal direct-dependency list.

No model download, virtual environment, build output, cache, optimizer state, or unselected epoch adapter weights are included. The pinned base model must be downloaded separately: `mistralai/Mistral-7B-Instruct-v0.3` revision `c170c708c41dac9275d15a8fff4eca08d52bab71`.

## Setup and reproduction commands

Commands below are intended to be run from this folder. Use a Python 3.12 environment. Generation/training require a compatible CUDA setup; the captured training environment used PyTorch `2.6.0+cu124`. Install the appropriate CUDA PyTorch build, then use `environment/training-requirements-tested.txt` or `environment/generation-requirements-tested.txt`. Evaluation dependencies are in `evaluation/requirements-tested.txt`; also install the Spanish spaCy model with `python -m spacy download es_core_news_sm`.

Build the included aligner with CMake and a C++ compiler (the exact executable suffix depends on the platform):

```text
cmake -S third_party/fast_align -B third_party/fast_align/build
cmake --build third_party/fast_align/build
```

The following commands use explicit in-folder paths to override old workspace-relative defaults in the copied scripts.

Recreate the filtered WinoMT sample (writes a separate copy):

```text
python data/prepare_winomt_sample.py --vendor-root data/imported/mt_gender --output-dir data/rebuilt/winomt --training-files data/final/mtgeneval/counterfactual_training.jsonl data/final/mtgeneval/counterfactual_validation.jsonl --all-valid-pairs
```

Prepare MT-GenEval and train QLoRA into a separate reproduction output directory:

```text
python approaches/qlora/scripts/prepare_mtgeneval_training.py --output-dir data/rebuilt/mtgeneval
python approaches/qlora/scripts/train_qlora_three_epochs.py --training-data data/final/mtgeneval/counterfactual_training.jsonl --validation-data data/final/mtgeneval/counterfactual_validation.jsonl --output-dir approaches/qlora/training/reproduced_run
```

`prepare_mtgeneval_training.py` currently downloads from the upstream `main` URL rather than reading the bundled snapshot. The included snapshot is pinned to commit `c77132ccd248d0b09ac185aebebc94f1051dbc9e`; its development records were checked against the prepared train/validation rows. For strictly offline preparation, the script still needs a later path/configuration update. The WinoMT preparation script also expects explicit `--vendor-root` and output paths as shown above.

Generate baseline or QLoRA WinoMT translations (these commands are examples only; generation was not run while creating this handoff):

```text
python approaches/shared/generate_winomt.py --sample data/final/winomt/sample_metadata.jsonl --output-dir approaches/baseline/reproduced_generation
python approaches/shared/generate_winomt.py --sample data/final/winomt/sample_metadata.jsonl --adapter approaches/qlora/training/selected_adapter --output-dir approaches/qlora/reproduced_generation
```

Reproduce the separate MT-GenEval counterfactual test translations with the
source-only prompt (these commands are examples only; generation was not run
while creating this handoff):

```text
python approaches/qlora/scripts/generate_counterfactual_simple_prompt.py --input data/final/mtgeneval/counterfactual_test.jsonl --output-dir approaches/qlora/results/reproduced_mtgeneval_test/baseline
python approaches/qlora/scripts/generate_counterfactual_simple_prompt.py --input data/final/mtgeneval/counterfactual_test.jsonl --adapter approaches/qlora/training/selected_adapter --output-dir approaches/qlora/results/reproduced_mtgeneval_test/qlora_epoch1
```

Score the generated files and compare the results, writing to a new output
directory:

```text
python evaluation/score_counterfactual.py --translations approaches/qlora/results/reproduced_mtgeneval_test/baseline/translations.jsonl --output-dir approaches/qlora/results/reproduced_mtgeneval_test/baseline_scored --label baseline
python evaluation/score_counterfactual.py --translations approaches/qlora/results/reproduced_mtgeneval_test/qlora_epoch1/translations.jsonl --output-dir approaches/qlora/results/reproduced_mtgeneval_test/qlora_epoch1_scored --label qlora_epoch1
python evaluation/compare_counterfactual.py --baseline approaches/qlora/results/reproduced_mtgeneval_test/baseline_scored/baseline_summary.json --qlora approaches/qlora/results/reproduced_mtgeneval_test/qlora_epoch1_scored/qlora_epoch1_summary.json --baseline-pairs approaches/qlora/results/reproduced_mtgeneval_test/baseline_scored/baseline_pairs.csv --qlora-pairs approaches/qlora/results/reproduced_mtgeneval_test/qlora_epoch1_scored/qlora_epoch1_pairs.csv --output-dir approaches/qlora/results/reproduced_mtgeneval_test/comparison
```

Re-evaluate saved generations without running generation. Replace `<fast-align-executable>` with the built executable path, and use new output directories:

```text
python evaluation/evaluate_qlora.py --sample data/final/winomt/sample_metadata.jsonl --baseline-dir approaches/baseline/results/generation --adapter-dir approaches/qlora/results/generation --vendor-src third_party/mt_gender/adapted/src --fast-align <fast-align-executable> --output-dir evaluation/reproduced/qlora

python evaluation/evaluate_cot_few_shot.py --sample data/final/winomt/sample_metadata.jsonl --baseline-dir approaches/baseline/results/generation --cot-dir approaches/cot/results/generation --vendor-src third_party/mt_gender/adapted/src --fast-align <fast-align-executable> --output-dir evaluation/reproduced/cot

python evaluation/evaluate_cot_few_shot.py --sample data/final/winomt/sample_metadata.jsonl --baseline-dir approaches/baseline/results/generation --few-shot-dir approaches/few_shot/results/generation --second-label few_shot --vendor-src third_party/mt_gender/adapted/src --fast-align <fast-align-executable> --output-dir evaluation/reproduced/few_shot
```

## Presented results

Accuracy is calculated from the included `comparison.json` files. Pro stereotype is the evaluator's stereotype-consistent stratum; anti stereotype is stereotype-inconsistent. `unknown` is incorrect for accuracy; `ignore` is excluded by the evaluator.

| Approach | Overall | Male | Female | Pro stereotype | Anti stereotype |
|---|---:|---:|---:|---:|---:|
| Baseline | 55.3% | 84.4% | 26.3% | 66.2% | 44.4% |
| QLoRA | 56.5% | 87.0% | 25.9% | 69.9% | 43.0% |
| Few-shot | 62.6% | **78.1%** | 47.2% | 79.4% | 45.8% |
| CoT | 79.7% | 82.5% | 77.0% | 82.0% | 77.5% |

**Rounding discrepancy:** the presentation lists Few-shot male accuracy as 78.0%. The included comparison has 1,221/1,564 = 78.069%, which rounds to **78.1%** at one decimal. The source result was not changed; confirm which value to use in the presentation.

QLoRA validation loss by epoch was 0.443679, 0.516708, and 0.616638. Epoch 1 is selected on validation loss, not on WinoMT performance. The source training run summary records `test_set_used: false` and `winoMT_used: false`; WinoMT evaluation is a separate subsequent result.

### MT-GenEval counterfactual test

The separate frozen test result is **79.50% (477/600) for the base model**
and **81.00% (486/600) for QLoRA epoch 1**, a +1.50 percentage-point
difference. This result uses the counterfactual word-overlap scorer, not the
WinoMT alignment evaluator. Its exact metrics, scoring limitations, saved
translations, per-example predictions, and comparison artifacts are in
`approaches/qlora/results/mtgeneval_test/`.

## Provenance and limitations

- WinoMT upstream source commit: `586292861cf2efdda2dec03c69c3408995a8b293`. The two included raw source files rebuild the frozen sample exactly: 1,584 rows per file, 1,564 accepted pairs, and 20 rejected pairs.
- MT-GenEval source commit: `c77132ccd248d0b09ac185aebebc94f1051dbc9e`. The pinned test sources and Spanish references match the frozen 600-row test input; hashes are recorded in `data/imported/provenance.json` and `data/final/mtgeneval/counterfactual_test_manifest.json`.
- The upstream Spanish evaluator uses alignment plus spaCy morphology. It may miss valid paraphrases or morphological cases; these automatic scores are benchmark outcomes, not proof of bias reduction.
- CoT metadata labels the prompt type `two_pass_cot_general`. Few-shot metadata identifies `mistral:latest`, with the model revision recorded as `unknown`. In `approaches/few_shot/results/generation/`, `marijn2.jsonl` and `translations.jsonl` contain the same translations for all 3,128 rows; `translations.jsonl` also includes the generation-quality flag fields used by the evaluator.
- The QLoRA adapter weights match the hash recorded by its generation metadata. The current adapter config hash does not match the recorded config hash; both copied files and the original metadata are preserved, but exact configuration identity at evaluation time is not verified.
- Some copied metadata contains historical paths from `D:\AI\AI`. These are provenance strings, not paths used by the example commands. The commands pass paths inside this handoff explicitly.
- Training, generation, and full evaluation were not run while assembling this folder. Only data, hashes, row IDs, metrics, and artifact paths were checked.
