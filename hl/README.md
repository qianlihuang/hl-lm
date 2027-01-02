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
python3 -m hl probe artifacts/cand_a_dev "He met a girl named Lily" ". She" ". He" --state last_lower --state prefix

# 8. Lock a dev run for independent review; confirmation is single-shot
python3 -m hl freeze artifacts/cand_a_dev
python3 -m hl confirm artifacts/cand_a_dev
```

In Record 9, `last_lower` is the committed word `named` and `prefix` is the unfinished run `Lily`.
Omit the state flags for other model layouts. Both continuations work through the public byte interface.

### Does the model follow a changed fact?

Change who receives a ball, then separately reorder the two transfers without
changing who gets it. The answer should switch only on the first edit. Try
one case after the [offline toy run](#compare-the-same-decisions) below.
Self-comparison must have zero fixes and regressions, even if the model is wrong.

```bash
python3 -m hl probe-set artifacts/toy artifacts/toy-pairs.json --case handoff-000
python3 -m hl compare-probes artifacts/toy-pairs.json artifacts/toy-pairs.json --case handoff-000
```

Omit `--case` on export for the full [story panel](stories.py). Each row has
an **anchor**, a **change** requiring the opposite answer and a **control**
requiring the original answer. The two exact suffixes stay fixed. The 32
`mention` rows change the only color, 64 `owner` rows exchange two initial
colors and 128 `handoff` rows exchange two recipients. Controls reorder
independent sentences. Rows reuse templates and prefixes. Treat these as
development diagnostics, never as independent stories or a selection score.

1. Run `python3 -m hl probe-set RUN OUT.json` for each trusted cal or dev run
   in its matching checkout. Use fresh paths under `artifacts/`. Each exact
   UTF-8 suffix is scored from reset, then all six scores are checked in
   reverse order. The scorer never supplies the label to the model.
2. Run `python3 -m hl compare-probes BASE.json CANDIDATE.json`. Comparison
   needs only the reports. It checks the panel including row order and labels,
   the observer, scorer and folds. A checksum catches accidental edits.
3. Start with `example_broken` or `example_failed_control`. Add `--case ID` to
   the comparison to see both loss matrices in anchor, change, control order.
   Columns follow `choices`. For a fast retry, pass `--case ID` at export in
   both checkouts. Check the full panel and ordinary bpb before drawing conclusions.

Within each cell, `candidate_cumulative_bits` and `base_cumulative_bits` give
the loss through each successive UTF-8 byte. The last entry equals the whole
suffix loss. For `mention-000`, compare entries 4 and 5 (counting from 1)
of the red and blue paths respectively to include the space after the color.
This reveals whether a preference changes before or after the noun without
reloading either model. See the [Record 9 examples](memory/README.md#check-the-unchanged-fact).

`flips` counts changed preferences in either direction. `pair_correct` requires
both anchor and change right. `all_correct` also requires the control right.
`fixed` and `broken` track this last test by ID. `control_flips` counts strict
reversals on the neutral edit. Ties count per context and earn neither a win
nor a flip. A margin is the incorrect loss minus the correct loss in bits.
For margins a, b, c, the log odds move by a + b toward the new answer and
by a − c toward that answer on the control. `mean_shift_bits` averages a + b,
cancelling a fixed spelling preference. Compare `mean_abs_shift_bits` and
`mean_abs_control_bits` to see how much either edit moves the odds. These
are conditional contrasts, separate from bits saved on the corpus.

To add new situations, pass `--panel PATH` with a JSON array like this one.
IDs must be unique. `answer` indexes the anchor and control choice from zero.
Shared prefixes with the same two choices must agree on the correct suffix.
Neither suffix may be a prefix of the other. Check the meaning of each edit
yourself. The exported report includes the supplied text. Keep it local and
use only synthetic or permitted development material.

```json
[
  {"id":"key-1", "family":"location", "choices":["box.", "bag."], "answer":1,
   "anchor":"The key is in the bag. It is in the ",
   "change":"The key is in the box. It is in the ",
   "control":"In the bag is the key. It is in the "}
]
```

You can also regroup questions after export. With two full story reports,
keep the same story and ask about Jack, then Sam. This uses the questions
already scored for `owner-025` and `owner-024` and needs no model or data.

```sh
python3 -m hl compare-probes base.json candidate.json --panel hl/memory/ask-jack.json --case ask-jack
```

On `compare-probes`, `--panel` uses the same JSON format as `probe-set`.
Both reports must match on the original panel and observer. Each prefix
must already have both choices together and the same expected completion.
Choice order may change. Conflicting saved losses for repeated prompts fail
the check. The result includes both panel digests. Regrouping the same
losses helps diagnose a failure, but provides no independent test data.

### Paired Feedback (`hl/feedback.py`)

`compare` enforces identical stage, `fit_sha256`, `eval_sha256`, `environment`, and aligned per-story IDs and byte lengths. It reports:

- Byte-weighted `gain_bpb` (`base_bpb - candidate_bpb`, positive is better) and total `saved_bits`
- Story win/loss/tie counts and paired story-level bootstrap 95% interval (`story_ci95`, recomputing the byte denominator per draw)
- Four post-hoc byte slices (`word_start`, `word_inside`, `gap_start`, `gap_inside`)
- Top 5 improved (`best`) and regressed (`worst`) story indices for targeted `replay --story`

### Compare delivery costs and warm speed

Use `costs` to ask how many bytes a lower bpb might save if it persists on
another volume of similar text. Existing aligned runs work offline. No model,
dataset or new timing run is required for the first command.

```bash
python3 -m hl costs artifacts/base_dev artifacts/cand_a_dev --bytes 100000000
```

For timing, run each `measure` command in the checkout that produced that
artifact, with the same interpreter and flags. Use fresh output paths, the
same machine, CPU allocation, load, story range and repeat count.

```bash
python3 -m hl measure artifacts/base_dev artifacts/base-time.json --start 0 --stories 32
python3 -m hl measure artifacts/cand_a_dev artifacts/cand-time.json --start 0 --stories 32
python3 -m hl costs artifacts/base_dev artifacts/cand_a_dev --bytes 100000000 \
    --measurements artifacts/base-time.json artifacts/cand-time.json
```

Each measurement loads a trusted local model once, warms it on the first
selected story, then times three passes by default. Every story starts with
a reset and must reproduce its stored loss. Warm throughput divides all timed
bytes by all timed seconds. It excludes loading and warm-up and includes the
judge's full distribution checks. The report keeps individual times, the new
load time and the original run's combined load and score time separate.
Platform checks cannot establish identical hardware or machine load.

Loss and the paired 95% story interval always cover the full aligned fold.
The default text volume is the number of scored bytes. Positive
`net_saved_bytes` favours the candidate. It equals text volume times
`gain_bpb / 8` minus the extra bytes delivered once. The interval projects
the loss uncertainty only. These are ideal coding estimates.

- Use `text_only_saved_bytes` when both models are already available.
- `artifact` charges for the saved model. With measurements,
  `artifact_plus_source` also charges for uncompressed source using the
  judge's definition. A native binary may have a different size.
- `candidate_saves` reports which side of `break_even_bytes` favours
  the candidate, or `always`, `never` or `tie` if there is no positive
  crossing. Positive `warm_extra_seconds` means a longer evaluation at
  the measured rates. Use speed and memory budgets appropriate to your
  workload. These commands leave selection and official scoring unchanged.

### Compare the same decisions

From a clean checkout, run this offline null control. It should report zero saved bits and all ties.

<!-- smoke -->
```bash
python3 -m hl run artifacts/toy --stage dev --smoke --prediction "Self-comparison ties on every story"
python3 -m hl trace artifacts/toy artifacts/toy.jsonl
python3 -m hl contrast artifacts/toy.jsonl artifacts/toy.jsonl
```
<!-- smoke -->

For two models, export each trusted run **in its own matching checkout** with
the same observer (`hl/trace.py` digest), trace format and scorer. Use the same stage, splits, `--story N` if
restricting to one story, and `--words` setting. Export checks the saved recipe
and artifact and requires unmodified predictions to reproduce every selected
story within 1e-7 bits. Keep local JSONL files under `artifacts/`. They contain
story hashes, offsets, lengths, top predicted byte IDs and losses. Treat them
as derived data. A checksum detects accidental changes, not forged evidence.
`contrast` reads the JSONL files only. It never loads a model.

Use `contrast BASE.jsonl CANDIDATE.jsonl`. Gains are base loss minus candidate
loss. ASCII letter runs define words. A repeat has already occurred in this
story ignoring ASCII case. `first_bits` and `rest_bits` are savings on the first
and remaining bytes. Add both groups and `separator_bits` to get `saved_bits`.
Use the example story and byte offset to locate both improvements and regressions.
When available, `nearby_win` pairs the largest first-byte regression with the
nearest improved word of the same repeat status in that story.
Extreme examples and disagreements are diagnostics, not representative samples.

The optional `--words` adapter observes the cached Record 8/9 distribution before
byte mixing. An inactive channel differs from an active channel with no target.
On common positive support the exact spelling probability is the probability
of its group (new or repeated) times its conditional probability inside that group.
`word_bits = group_bits + within_bits` compares log probabilities. Rank counts
use one plus the number of strictly more probable spellings. Never add these
word-channel measurements to byte savings or feed the target labels to prediction.

Reproduce the [Record 9 case](memory/record9.json) with a full Record 9 dev run
at seed 8122026. Each command loads a fresh artifact. These interventions
disable inference paths only. An ablated trace is expected to differ from its run.

```bash
python3 -m hl trace artifacts/r9 artifacts/off.jsonl --words --disable both
python3 -m hl trace artifacts/r9 artifacts/svd.jsonl --words --disable em
python3 -m hl trace artifacts/r9 artifacts/em.jsonl --words --disable svd
python3 -m hl trace artifacts/r9 artifacts/both.jsonl --words
python3 -m hl contrast artifacts/off.jsonl artifacts/both.jsonl --singles artifacts/svd.jsonl artifacts/em.jsonl
```

`interaction_bits` is the joint saving minus both separate savings. A negative
value means adding individual benefits overstates the combined result. For four
independently refitted candidates the operator must verify which mechanisms changed.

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

### What transfers to another task?

`hl/eval.py` also runs as one standard-library file (`python3 hl/eval.py --help`).
It accepts completed trial logs and scores from an independent judge. The task
owner supplies data, training, model checks, diagnostics and the judge. Only
HL-LM uses the byte protocol, word-channel adapter and record rules above.

An existing plan uses `base_bpb` and lower is better. For a different scalar
metric add, for example, `"metric":{"name":"MCC","direction":"max","target_gain":0.01}`
to the plan **before** starting. Each hidden task then supplies `base_score`
and a `submissions` map of frozen candidate IDs to raw scores. Signed scores
are allowed. For `max` the gain is candidate minus base. For `min` it is base
minus candidate. Report `dev_gain` in that same direction. Positive uplift
always favors B. The example target of 0.01 is illustrative. It determines
`rate_at_target`, never whether a submission counts. Use one metric and one
comparable scale per plan. Do not average bpb and MCC in one study.

### Evaluate tools and memory separately

Start with paired fresh sessions under a single frozen plan. Hold the agent,
brief, base, prior, judge, tasks, seeds and total budget fixed. Vary just the
environment version. Predeclare the target and stopping rule. Keep results from
other arms and hidden tasks outside the sessions. Log prior use of each split.
Reusing a development panel does not create an independent replication.

For multiple rounds, add `"rounds": 2` and `"memory": {"A":"reset","B":"keep"}`
to the plan with **the same** `env` version on both arms. To isolate a tool
change, vary `env` and keep both memory policies identical. In each ledger
trial replace `used` with an ordered `steps` list. For example, starting from
`"prior":"cold"` a keep arm can report

```json
[
  {"memory_in":"cold","memory_out":"notes-1","evidence":"dev-1","decision":"ablate",
   "used":{"wall_s":20,"core_s":60,"usd":0.2,"tokens":1500,"dev_calls":1}},
  {"memory_in":"notes-1","memory_out":"notes-2","evidence":"dev-2","decision":"freeze",
   "used":{"wall_s":15,"core_s":40,"usd":0.1,"tokens":1000,"dev_calls":1}}
]
```

In a reset arm both inputs must be `cold`. Use immutable references to the
memory snapshots and decision evidence. Include failures and their cost.
Only the final candidate and its dev gain go on a submitted trial. A failed
trajectory may end early. The freezer sums all rounds and the judge scores
one result per trajectory. The independent unit is a paired search, never
an individual story or round. See the [executable ledger examples](../tests/test_hl_eval.py).
The operator is responsible for actual isolation, metering and one-time hidden
evaluation. The offline scorer can check the submitted records only.

---

## 4. PR Scope Guard (`hl/scope.py`)

CI runs `python3 -m hl.scope <base_sha>` on every PR to keep model records and environment changes cleanly separated:

- **Immutable paths** (`scripts/prepare_data.py`, `scripts/eval.py`, `hl_lm/interface.py`, `tests/test_rules.py`, `tests/test_evaluator.py`) are always rejected.
- **Model PRs** (`hl_lm/` and/or one new `records/NNN_name.json`) cannot mix in `hl/`, workflow, or script edits, and may only append one leaderboard row to `README.md`.
- **Environment PRs** (`hl/`, `tests/test_hl*.py`, contributor docs, CI) cannot touch `hl_lm/`, `records/`, `scripts/`, or leaderboard rows in `README.md`.

---

## 5. Research Memory

Read [prior findings and known failure modes](memory/README.md) before starting a new model or environment experiment.
