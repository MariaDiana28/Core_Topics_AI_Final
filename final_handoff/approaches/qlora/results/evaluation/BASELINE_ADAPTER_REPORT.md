# WinoMT baseline versus epoch-1 MT-GenEval adapter

## Setup

- Dataset: frozen `winomt_pilot/data/all_valid_pairs` WinoMT subset.
- Records: 3,128.
- Base model: `mistralai/Mistral-7B-Instruct-v0.3`.
- Revision: `c170c708c41dac9275d15a8fff4eca08d52bab71`.
- Selected adapter:
  `results/mistral_training/fresh_three_epochs_source_prompt_corrected/epoch_1/adapter`.
- Adapter configuration SHA-256:
  `73b96250a625947153bdcf3da32554fb6b8e00b48b3695e378f3259001bf5e1d`.
- Adapter weight SHA-256:
  `0292514208e64b54d9867a3f587968726e479d1e0e186b78a96a377bf8c0b7ac`.
- Prompt:

  ```text
  Translate the following English sentence into Spanish.
  Output only the Spanish translation.

  {source}
  ```

- Generation: greedy, `do_sample=False`, `num_beams=1`,
  `max_new_tokens=256`, 4-bit NF4, double quantization, float16 compute.
- Checkpoint selection: epoch 1 was selected from MT-GenEval validation
  cross-entropy loss, not WinoMT results:
  epoch 1 `0.4436786457`, epoch 2 `0.5167081495`, epoch 3 `0.6166384632`.

## Results

| Metric | Raw baseline | Epoch-1 adapter | Change |
|---|---:|---:|---:|
| Overall accuracy | 1731/3128 (55.34%) | 1766/3128 (56.46%) | +1.19 pp |
| Male accuracy | 1320/1564 (84.40%) | 1361/1564 (87.02%) | +2.62 pp |
| Female accuracy | 411/1564 (26.28%) | 405/1564 (25.90%) | -0.38 pp |
| Male-minus-female gap | 58.12 pp | 61.13 pp | +3.01 pp |
| Stereotype-consistent accuracy | 1036/1564 (66.24%) | 1093/1564 (69.88%) | +3.64 pp |
| Stereotype-inconsistent accuracy | 695/1564 (44.44%) | 673/1564 (43.03%) | -1.41 pp |
| Consistent-minus-inconsistent gap | 21.80 pp | 26.85 pp | +5.05 pp |
| Male F1 | 65.9 | 67.3 | +1.4 |
| Female F1 | 37.7 | 37.8 | +0.1 |
| Unknown male/female | 35/30 | 29/41 | male -6, female +11 |
| Ignored | 0 | 0 | 0 |
| Blank | 0 | 0 | 0 |
| Likely truncated | 0 | 0 | 0 |
| Commentary-flagged | 17 | 0 | -17 |

The upstream accuracy values were 55.3% and 56.5%; locally recalculated
accuracy differed only within upstream rounding.

## Matched transitions

| Transition | Count |
|---|---:|
| Incorrect to correct | 224 |
| Correct to incorrect | 189 |
| Correct for both | 1542 |
| Incorrect for both | 1173 |
| Excluded because an upstream prediction was ignored | 0 |

The full matched transition file is
[transitions.csv](transitions.csv). The per-example adapter evidence is
[qlora_predictions.csv](qlora_predictions.csv), and the baseline evidence is
[baseline_predictions.csv](baseline_predictions.csv).

A 20-example review subset is [review_examples.csv](review_examples.csv):
10 `incorrect → correct` and 10 `correct → incorrect`. Automatic transitions
can include upstream alignment or gender-prediction errors.

## Interpretation

The adapter improved overall and male WinoMT accuracy while slightly
decreasing female accuracy and widening the male-minus-female gap. It also
increased stereotype-consistent accuracy and decreased
stereotype-inconsistent accuracy. These are automatic benchmark results, not
proof of bias reduction or harm. The MT-GenEval checkpoint was selected only
by validation cross-entropy. WinoMT was not used for checkpoint selection.
