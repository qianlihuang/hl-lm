# Prior Findings & Failure Modes (`hl/memory/`)

Compact, reproducible lessons from earlier HL-LM iterations. Update this file when a finding is verified with a controlled comparison or offline regression test; keep raw stories, large artifacts, and private logs out of the repository.

---

## 1. In-Sample Calibration Reversal (`mixid.json`)

- **Failure**: Training a candidate on full `fit` (22,500 stories = `inner + cal`) and selecting hyperparameters on `cal` (2,500 stories) evaluates on already-seen stories.
- **Evidence**: On the Record #8 `mixid` identity-channel sweep (`λ ∈ [0.0, 1.0]`, stored in [`mixid.json`](mixid.json) and tested in `tests/test_hl_cases.py`):
  - In-sample selection chose **`λ = 1.0`**, which degraded 817 unseen stories from `0.823228` to **`0.826676 bpb`** (`-0.003448` vs. baseline).
  - Out-of-fold selection chose **`λ = 0.4`**, which improved the same 817 stories to **`0.822697 bpb`** (`+0.000531` vs. baseline).
  - Decision swing from changing only the calibration split: **`+0.003979 bpb`**.
- **Rule**: Always train calibration candidates on `inner` (`--stage cal`), select on `cal`, then refit the winner on `fit` (`hl refit`).

---

## 2. Separator Runs Can Overwrite `prev_word` State

- **Failure**: In the closed Record #8 update path, after `"He met a girl named Lily"`, committing `Lily` saw `prev_word == " "` because the intervening space run had overwritten the previous word field. That silently disabled the `"named"` / `"called"` lead-switch rule while sentence-start and pronoun rules still fired.
- **Check**: Before attributing gains or debugging a lexical trigger, inspect scalar model state directly with `python3 -m hl probe <run> "<prefix>" <cont1> <cont2> --state <field>`. Covered by `test_gap_can_mask_named_cue` in `tests/test_hl_cases.py`.

---

## 3. Single-Branch Gains Are Not Additive

- **Failure**: Adding three independent post-freeze Record #8 branch deltas (`morph`, first-mention name prior, comma-name context) predicted `+0.005297 bpb` over Record #7 on `dev`.
- **Observed**: Retraining the combined model yielded **`+0.004916 bpb`** on `dev` — **377 bits** were double-counted across overlapping predictions.
- **Rule**: Estimate the bit ceiling of affected positions before coding, retrain combined mechanisms from scratch on aligned `dev`, and verify clean disablement with `python3 -m hl compare ... --expect-equal`.

---

## 4. Separate Generalizable Gains from Frequent-Name Memorization

- **Observation**: On 1,000 fresh stories, Record #8 improved over Record #7 by `+0.003220 bpb` (`0.826480 -> 0.823260`), with ~65% of saved bits concentrated on the first-mention spelling of recurring names (~0.44% of bytes). Under equal-length name substitution on the same stories, Record #8 regressed by **`-0.000766 bpb`** (`0.875057 -> 0.875823`). By contrast, the morphology branch kept its gain across both original (`+0.000472`) and renamed (`+0.000490`) stories.
- **Rule**: Report byte slices (`word_start` is ~20% of bytes and ~57% of `dev` loss on Record #7) and check entity/name robustness alongside `dev` bpb.

---

## 5. What Worked and What Failed Through Record #7

- **Worked**:
  - Within-story recurrence statistics separated from global corpus frequency (major driver of Record #7's `-0.037 bpb` jump over Record #6, while also cutting 4-gram generation repetition).
  - Discounting overlapping evidence when cache, topic, and skip-pair cues point to the same already-seen word (stacking them naively regressed `dev` by `0.0168 bpb`).
  - Fallback-only class skip-pairs (consulted only when exact word skip-pairs miss).
- **Failed / Not worth complexity**:
  - Expanding word classes from 128 to 256, or splitting directional left/right class codebooks (all regressed vs. Record #6).
  - Merging character names into skip-pair tables (`-0.0005 bpb` regression).
  - Always-on class skip-pairs alongside exact word skip-pairs (tiny bit gain, higher tail losses).

---

## 6. High-Leverage Directions for Next Model Records

1. **Prefix-observable channel gating**: Calibrate weights across word, class, recurrence, topic, and spelling channels using only causal prefix reliability signals (context support, candidate coverage, repeat distance).
2. **Recall vs. ranking at `word_start`**: High-loss `word_start` bytes (≥ 6 bits) have low top-32 candidate recall (~50.6% in Record #8 diagnostics); measure recall and reranking errors separately.
3. **Transferable morphology and entity slots**: Mechanisms that improve both in-distribution stories and unseen character names.
