# AGENTS.md — Guide for Coding Agents Contributing to HL-LM

If you are a coding agent (Codex, Claude Code, Antigravity, Gemini, etc.) iterating on **HL-LM**, follow this contract strictly:

## Pick a contribution

- **Environment PR**. Work in `hl/` and `tests/test_hl*.py`. Include a reproducible failure, a control and evidence that the new workflow helps. Keep the champion, records, leaderboard and benchmark scripts unchanged. No official run is needed.
- **Model PR**. Improve the champion in `hl_lm/` under the record rules below. The installed model must work without `hl/`. Submit only eligible records.

## Before a model experiment

1. Read the [research guide](hl/README.md) and [prior findings](hl/memory/README.md). Start from a reproducible error and a nearby success. Estimate how many total bits the proposed change could recover and what observation would rule it out.
2. Record the hypothesis before scoring. Use `inner` to train each calibration candidate and `cal` to choose weights. Refit the winner on `fit`. Using a full-fit model on `cal` leaks all calibration stories.
3. Compare on the same `dev` fold as the reference. Replay regressions, disable the mechanism to check the ablation and rerun the combined model before adding up gains.
4. Save what failed and when to retry. Freeze the selected dev run before independent review. Leave confirmation to the operator. Never use official validation to select variants.

## Commands for an eligible model submission

```bash
# 1. Prepare canonical dataset (once, ~21.4 MB download, SHA-256 verified)
python3 scripts/prepare_data.py

# 2. Fast compliance, causality, offline & reset-invariance tests (< 1s)
python3 -m unittest discover -s tests -v

# 3. Official benchmark evaluation
python3 scripts/eval.py --save-record records/NNN_your_idea.json
```

## Non-Negotiable Constraints (see `RULES.md`)

1. **Zero Neural Networks**: No MLP/RNN/LSTM/CNN/Transformer/SSM, no backpropagation, no pretrained weights/embeddings, no external APIs, no `torch`/`jax`/`tensorflow`/`transformers`/`onnxruntime`.
2. **Permissive Non-Neural Methods Allowed**: Statistical N-grams, Kneser-Ney, PPM, suffix trees/automata, context mixing, grammar/MDL compression, program synthesis, symbolic rules, decision trees/GBDT, linear/ridge/logistic models, kernel methods, SVD/PCA/spectral features, retrieval, and within-story dynamic caches (must reset cleanly on `reset()`).
3. **Train ONLY on `data/train.txt`**: Never read `data/val.txt` during training, never hardcode phrases from `val.txt`, and never mutate trained weights during `update()`.
4. **Do NOT edit immutable harness files**: Leave `scripts/prepare_data.py`, `scripts/eval.py`, `hl_lm/interface.py`, `tests/test_rules.py`, and `tests/test_evaluator.py` untouched.
5. **Model PR merge bar**: Improve `val_bpb` by at least `0.005` over `main` (or match/beat `val_bpb` with ≥ 20% smaller artifact or ≥ 2× faster eval), without Franken-ensembling unrelated past models.
