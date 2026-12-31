# HL Research Environment (`hl/`)

Train-only research tooling, paired feedback, causal probes, and offline A/B environment scoring for **HL-LM**.

- **Champion isolation**: `hl_lm/` never imports `hl/`. Only `hl_lm` is packaged as the runtime distribution (`pyproject.toml`).
- **Benchmark boundary**: Nothing in `hl/` reads `data/val.txt` or modifies official records. Only `scripts/eval.py` produces official leaderboard scores.
- **No external dependencies**: Standard library only (Python 3.10+).

---

## 1. Train-Only Folds (`hl/splits.py`)

`hl/splits.py` deterministically partitions the canonical `data/train.txt` (25,000 stories; default seed `8122026`) into disjoint research folds:

| Fold | Stories | Role |
|---|---:|---|
| `inner` | 20,000 | Train calibration candidates |
| `cal` | 2,500 | Select weights or hyperparameters (strictly disjoint from `inner`) |
| `fit` | 22,500 | `inner + cal`; refit the selected candidate |
| `dev` | 1,250 | Paired comparison, slice attribution, and counterexample replay |
| `confirm` | 1,250 | Operator-only single-shot check after `freeze` |

`fit` contains `cal`, so scoring a full-`fit` artifact on `cal` is rejected. Duplicate stories (after trimming whitespace and normalizing line endings) and noncanonical `data/train.txt` files are rejected.

Use `--smoke` on `run` to exercise the full protocol offline on the built-in synthetic `TOY` corpus without downloading `data/train.txt`.

---

## 2. Experiment CLI (`python3 -m hl`)

Every run binds code (`hl_lm/`), relevant environment flags (`HL_LM_*`, `PYTHONHASHSEED`), Python version, scorer digest, fit/eval split digests, and the saved artifact hash. Output directories must be fresh.

```bash
# 1. Calibrate on inner -> cal (state hypothesis before scoring)
python3 -m hl run artifacts/cand_a --stage cal --prediction "Expected effect on cal"
python3 -m hl run artifacts/cand_b --stage cal --prediction "Alternative setting"

# 2. Choose by independent calibration bpb
python3 -m hl select artifacts/cand_a artifacts/cand_b

# 3. Refit the winning recipe on fit (22,500) and score dev (1,250)
python3 -m hl refit artifacts/cand_a artifacts/cand_a_dev

# 4. Compare aligned dev runs (positive gain_bpb means candidate is better)
python3 -m hl compare artifacts/base_dev artifacts/cand_a_dev

# 5. Verify an ablation recovers the reference loss row-for-row
python3 -m hl compare artifacts/base_dev artifacts/ablation_dev --expect-equal

# 6. Replay stored losses or inspect the highest-loss bytes of a regression story
python3 -m hl replay artifacts/cand_a_dev
python3 -m hl replay artifacts/cand_a_dev --story 568

# 7. Probe exact UTF-8 continuations and scalar model state after a causal prefix
python3 -m hl probe artifacts/cand_a_dev "He met a girl named Lily" ". She" ". He" --state prev_word

# 8. Lock a dev run for independent review; confirmation is single-shot
python3 -m hl freeze artifacts/cand_a_dev
python3 -m hl confirm artifacts/cand_a_dev
```

### Paired Feedback (`hl/feedback.py`)

`compare` enforces identical stage, `fit_sha256`, `eval_sha256`, `environment`, and aligned per-story IDs and byte lengths. It reports:

- Byte-weighted `gain_bpb` (`base_bpb - candidate_bpb`, positive is better) and total `saved_bits`
- Story win/loss/tie counts and paired story-level bootstrap 95% interval (`story_ci95`, recomputing the byte denominator per draw)
- Four post-hoc byte slices (`word_start`, `word_inside`, `gap_start`, `gap_inside`)
- Top 5 improved (`best`) and regressed (`worst`) story indices for targeted `replay --story`

---

## 3. Evaluating Research Environments (`hl/eval.py`)

Keep three evaluation targets separate:

1. **Model**: Fixed data and judge (`scripts/eval.py`) → official `val_bpb`, artifact size, eval speed.
2. **Single research tool**: Fixed candidate pool and budget → selection quality on unseen stories (see `hl/memory/mixid.json`).
3. **Full research environment**: Fixed coding agent, starting model, prompt, tasks, seeds, and total resource budget (`wall_s`, `core_s`, `tokens`, `usd`, `dev_calls`) → paired A/B uplift on hidden evaluation tasks.

`python3 -m hl.eval` provides the offline ledger freezer and scorer:

```bash
python3 -m hl.eval plan plan.json
python3 -m hl.eval freeze plan.json ledger.json locked.json
python3 -m hl.eval score locked.json hidden.json
```

Scoring rules enforced by `hl/eval.py`:

- Every planned `(task, seed, arm)` cell must appear exactly once; missing or duplicate rows are rejected.
- `noop`, `timeout`, `invalid`, `failed`, or over-budget runs fall back to the baseline (`gain = 0`). Valid submissions with negative gain remain negative.
- Tasks are weighted equally (macro-averaged), with hierarchical bootstrap intervals (`tasks` then paired trials).
- `score` binds `hidden.json` to the frozen ledger digest and verifies all derived budget flags so post-hoc cherry-picking or extra candidates fail validation.

---

## 4. PR Scope Guard (`hl/scope.py`)

CI runs `python3 -m hl.scope <base_sha>` on every PR to keep model records and environment changes cleanly separated:

- **Immutable paths** (`scripts/prepare_data.py`, `scripts/eval.py`, `hl_lm/interface.py`, `tests/test_rules.py`, `tests/test_evaluator.py`) are always rejected.
- **Model PRs** (`hl_lm/` and/or one new `records/NNN_name.json`) cannot mix in `hl/`, workflow, or script edits, and may only append one leaderboard row to `README.md`.
- **Environment PRs** (`hl/`, `tests/test_hl*.py`, contributor docs, CI) cannot touch `hl_lm/`, `records/`, `scripts/`, or leaderboard rows in `README.md`.

---

## 5. Research Memory

Read [prior findings and known failure modes](memory/README.md) before starting a new model or environment experiment.
