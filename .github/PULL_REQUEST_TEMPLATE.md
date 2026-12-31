<!-- Keep the section matching your PR. Submit environment changes and models separately. -->

## Research environment

- What research decision or failure motivated the change?
- How can a reviewer reproduce it offline?
- What changed in the control comparison? Include cost, regressions and limitations.

- [ ] Model, benchmark, records and leaderboard are unchanged
- [ ] Included regression tests or a replay, without raw stories or private data
- [ ] `python3 -m unittest discover -s tests -v` passes

## Model record

- **New `val_bpb`**: `?.??????` (previous `main`: `?.??????`, delta: `-0.????`)
- **Artifact size (`artifact_bytes`)**: 
- **Code size (`code_bytes`)**: 
- **Train / Eval time**: `??s` train / `??s` eval (`?? bytes/s`)
- **Hardware / Dependencies**: (e.g., Apple M2 / Python stdlib + numpy)
- **Built with Coding Agent?**: (optional — e.g., Human / Codex / Claude Code / Gemini)

## Method (1–3 sentences)

Briefly explain the core idea behind this improvement:

## Verification Checklist

- [ ] Strictly zero neural networks, zero backpropagation, zero pretrained weights, zero external APIs (`RULES.md`)
- [ ] Only trained on `data/train.txt` (no external data, no validation peeking)
- [ ] Did not modify `scripts/prepare_data.py`, `scripts/eval.py`, `hl_lm/interface.py`, `tests/test_rules.py`, or `tests/test_evaluator.py`
- [ ] `python3 -m unittest discover -s tests -v` passes
- [ ] `python3 scripts/eval.py --save-record records/NNN_name.json` passes and record JSON is committed
- [ ] Updated the Leaderboard table in `README.md`

## Sample Generation (optional)

Paste one sample output from `scripts/eval.py`:
```text

```
