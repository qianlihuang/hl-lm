# HL-LM — Heuristic Learning Language Model

An open, PR-driven benchmark asking a simple question:

> **How close can a zero-neural-network, code-driven language model get to a Transformer on the exact same text corpus?**

Inspired by Jiayi Weng's [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/), [`modded-nanogpt`](https://github.com/KellerJordan/modded-nanogpt), and [`parameter-golf`](https://github.com/openai/parameter-golf).

**Two ways to contribute**

- Improve the [current model](hl_lm/) and submit an eligible record. Lower `val_bpb` is better.
- Improve [how we find better models](hl/README.md). Research PRs can contribute train-only diagnostics, reproducible experiments and tests of search quality without changing the champion.

Humans and **Coding Agents** (Codex, Claude Code, Antigravity, Gemini, `autoresearch`-style loops) are both welcome. See [`RULES.md`](RULES.md) and [`AGENTS.md`](AGENTS.md).

---

## Leaderboard (`hl-lm-v0.1`)

Evaluated strictly byte-by-byte on the canonical **TinyStoriesV2-GPT4** split (`25,000` train stories / `19.97 MB` UTF-8 → `1,000` held-out val stories / `808 KB` UTF-8).

| # | `val_bpb` ↓ | Artifact | Code | Eval Speed | Method | Contributor | Record |
|---:|---:|---:|---:|---:|---|---|---|
| — | `8.000000` | — | — | — | Uniform over 256 bytes (reference) | — | — |
| **0** | **`1.947103`** | 199 KB | 7.0 KB | 84.9 KB/s | Pure-Python interpolated Order-3 Byte N-gram | `@qianlihuang` | [`000`](records/000_baseline_ngram3.json) |
| **1** | **`1.094226`** | 31.64 MiB | 5.05 KiB | 26.6 KB/s | Order-14 byte PPM with update exclusion and per-order discounts (81 lines) | `@qianlihuang` | [`001`](records/001_byte_ppm.json) |
| **3** | **`0.889244`** | 49.05 MiB | 48.34 KiB | 6.7 KB/s | Byte PPM + IMKN word and class 5-grams with story openings, dialogue and class-based punctuation | `@muma378`, `@qianlihuang` | [`003`](records/003_story_context.json) |
| **4** | **`0.872486`** | 14.15 MiB | 19.41 KiB | 3.2 KB/s | Word and separator runs with learned classes and adaptive byte backoff | `@qianlihuang` | [`004`](records/004_word_runs.json) |
| **5** | **`0.862904`** | 15.38 MiB | 22.45 KiB | 3.2 KB/s | Longer word, class and byte contexts with lossless suffix and continuation coding | `@qianlihuang` | [`005`](records/005_kept_context.json) |
| **6** | **`0.861295`** | 15.38 MiB | 25.80 KiB | 8.3 KB/s | Word-boundary spelling mix with [Cython run prediction](https://github.com/qianlihuang/hl-lm/pull/6#method) | `@qianlihuang` | [`006`](records/006_boundary_backoff.json) |
| **7** | **`0.824377`** | 15.68 MiB | 31.74 KiB | 8.1 KB/s | Story recurrence, overlap-discounted cues, and class skip-pair fallback with [Cython run prediction](https://github.com/qianlihuang/hl-lm/pull/7#method) | `@qianlihuang` | [`007`](records/007_story_recurrence.json) |
| **8** | **`0.784349`** | 17.06 MiB | 64.00 KiB | 7.3 KB/s | [Pairwise logistic mixing](hl_lm/_learn.py) of word, separator and byte predictions with story-level cues | `@Missyinlll` | [`008`](records/008_adaptive_mixing.json) |
| **9** | **`0.776354`** | 17.25 MiB | 102.63 KiB | 3.9 KB/s | Adaptive word, separator and byte mixing with document SVD, EM topics, discourse cues and an OOV cache | `@Missyinlll`, `@qianlihuang` | [`009`](records/009_adaptive_spectral_mixing.json) |
| **10** | **`0.769478`** | 17.56 MiB | 215.33 KiB | 3.6 KB/s | Entity status, longest-suffix copy, neighbor analogy grafting, discourse anchors, token odds and reliability bands | `@qianlihuang` | [`010`](records/010_story_context.json) |
| **11** | **`0.768181`** | 11.09 MiB | 259.06 KiB | 3.5 KB/s | Full-tree bottom-up KL residual pruning and lossless hierarchical prefix-announced storage | `@qianlihuang` | [`011`](records/011_residual_pruning.json) |

*Neural Transformer reference lines (1M / 10M GPT trained strictly on the same `data/train.txt`) coming soon — PRs adding reproducible reference measurements are welcome.*

---

## Quickstart (Zero Dependencies)

Record #0 runs on the Python 3 standard library alone — no `pip install` required.

```bash
git clone https://github.com/qianlihuang/hl-lm.git
cd hl-lm

# 1. Download & verify the canonical split (~21.4 MB, SHA-256 checked)
python3 scripts/prepare_data.py

# 2. Run compliance, causality, offline & reset-invariance tests (< 1s)
python3 -m unittest discover -s tests -v

# 3. Train, save/reload, verify, and score val_bpb
python3 scripts/eval.py

# 4. Generate a story continuation from the trained model
python3 scripts/generate.py --prompt "Once upon a time, there was a little girl named Lily who "
```

For a quick local run, use `python3 scripts/eval.py --max-train-stories 20 --max-val-stories 2`. Story limits, custom model entry points and noncanonical splits produce `hl-lm-v0.1-debug` results. Only full runs with the default model and verified splits can use `--save-record`.

---

## Try the research loop

From a source checkout, run a tiny experiment without a download or any external service.

```bash
python3 -m hl run artifacts/demo --stage cal --smoke --prediction "Check train-only calibration"
python3 -m hl refit artifacts/demo artifacts/dev
python3 -m hl replay artifacts/dev --story 0
```

Use fresh output paths for each attempt. See the [research guide](hl/README.md) for paired losses, causal probes, ablations and fixed-budget comparisons of coding environments. Only `scripts/eval.py` can produce official scores.

## Sample Output Evolution

**Record #0 (`1.947103` bpb — Order-3 Byte N-gram, `temp=0.8`):**

```text
Once upon a time, there was a little girl named Lily who park. The cake said to dre box.
Sue was said in the doll saisy spon a broked of ther axe a nicd your somed mass inside.
The  He witchide to on the saited a fried aroom. He room pla
```

Watch this sample evolve from 3-byte babble → grammatical English → coherent stories as PRs climb the leaderboard.

---

## Rules at a Glance

Read the full rules in [`RULES.md`](RULES.md). In short:

1. **Zero Neural Networks (Permissive Non-Neural Boundary)**:
   - **Forbidden** at train/eval time: neural networks (MLP/RNN/LSTM/CNN/Transformer/SSM), backpropagation, pretrained weights/embeddings, external corpora, external APIs, or network access.
   - **Allowed**: N-grams, Kneser-Ney, PPM, suffix trees/automata, context mixing, grammar/MDL compression, symbolic/program search, retrieval, within-story dynamic caches, decision trees/GBDT, linear/ridge/logistic models, kernel methods, SVD/PCA/spectral methods, and compiled C/C++/Rust/NumPy/SciPy code.
   - **Allowed at development time**: any human intelligence or Coding Agent.
2. **Causal & Tokenizer-Agnostic**: Models implement `BaseHLLM` (`train`, `save`, `load`, `reset`, `predict() -> 256 probs`, `update(byte)`). Internally you can use bytes, characters, words, BPE, syntax trees, or state machines — `scripts/eval.py` scores exact causal UTF-8 **`val_bpb`**.
3. **Reproducibility checks**: `scripts/eval.py` checks imports, blocks common Python socket calls, validates byte probabilities and compares individual story losses across two orders on a deterministic sample. Scoring starts from a fresh artifact load. These checks catch common mistakes. Contributors remain responsible for compliance, and maintainers should rerun submissions in an isolated environment.
4. **Model PR merge bar**: Beat current `main` by **`≥ 0.005` bpb** (or match/beat `val_bpb` with ≥ 20% smaller artifact or ≥ 2× faster eval), without Franken-ensembling unrelated past models and without modifying the immutable harness files.

---

## Ideas for model experiments

Start from an observed failure and compare with the current champion.

- **Higher-order PPM / Modified Kneser-Ney** (order 5–8 byte/char smoothing)
- **Word or BPE tokenizer + prefix-trie byte marginalization** (unlocks multi-word semantics while staying exact at the byte interface)
- **Within-story dynamic cache / induction-head copy mechanism** (tracks character names like `Lily`, `Max`, objects, and recurring phrases inside each story)
- **Context Mixing (PAQ/CM-style)** combining byte, word, skip-gram, and match models via online logistic/linear mixing
- **Classical ML predictors**: Ridge regression / kernel / GBDT / SVD features over lexical and structural context
- **Grammar & narrative state induction**: discovering story templates, entity tracking, and dialogue turn structure from `data/train.txt`

---

## Repository Layout

```text
hl-lm/
├── hl/                    # Train-only research, replay, environment evaluation and notes
├── hl_lm/
│   ├── interface.py       # Immutable BaseHLLM contract
│   └── model.py           # <--- Edit this to beat the record!
├── scripts/
│   ├── prepare_data.py    # Downloads & SHA-256 verifies TinyStoriesV2-GPT4 split
│   ├── eval.py            # Immutable offline/no-NN/causal val_bpb evaluator
│   └── generate.py        # Prompt continuation CLI
├── tests/
│   └── test_rules.py      # Fast CI compliance & causality suite
├── records/
│   └── 000_baseline_ngram3.json
├── RULES.md
└── AGENTS.md
```

## License

MIT
