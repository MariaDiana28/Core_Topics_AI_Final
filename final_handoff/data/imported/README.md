# Imported data snapshots

These are the original data files needed to inspect and reproduce the selected experiments. SHA-256 hashes, upstream URLs, and commits are recorded in `provenance.json`.

- `mt_gender/data/aggregates/en_pro.txt` and `en_anti.txt`: original WinoMT source files at commit `586292861cf2efdda2dec03c69c3408995a8b293`. They rebuild the frozen **filtered paired subset: 3,128 examples / 1,564 pairs** exactly. The full upstream repository is not copied; its relevant source code, README, and license are separated under `third_party/mt_gender/`.
- `mt_geneval/`: files for QLoRA preparation and the MT-GenEval test, pinned to `c77132ccd248d0b09ac185aebebc94f1051dbc9e`. The four counterfactual development source/reference files match all prepared train/validation rows. The test snapshot includes both English sources and Spanish references; all four files match the frozen 600-example test input in `data/final/mtgeneval/counterfactual_test.jsonl`. The context files are included because the copied preparation script reads/writes contextual diagnostics. The test result is separate from WinoMT and is described in `approaches/qlora/results/mtgeneval_test/README.md`.

Original upstream README/license snapshots are retained in each dataset directory. No raw file has been edited.
