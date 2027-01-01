# Evidence for the next experiment

[PR #8](https://github.com/qianlihuang/hl-lm/pull/8) was closed without merging.
The accepted [Record 8](https://github.com/qianlihuang/hl-lm/commit/85b77dcf021e397ee4f6fb3be62f13d66da67f44)
came from [PR #10](https://github.com/qianlihuang/hl-lm/pull/10). Keep the two histories separate.
Positive gains below mean fewer bits. All examples are development evidence.

Run `python3 -m unittest discover -s tests -p 'test_hl*.py'` offline. Named checks below
exercise a controlled example or verify the arithmetic of stored aggregates. Only a
fresh replay with the original recipe can verify an empirical result end to end.
Add a lesson when a check changes a decision. Include the source revision, scope,
counterexample, retry condition and a test. Leave traces, stories and artifacts out of git.

### Check the unchanged fact

**Scope** [Record 8](https://github.com/qianlihuang/hl-lm/commit/85b77dcf021e397ee4f6fb3be62f13d66da67f44)
and [Record 9](https://github.com/qianlihuang/hl-lm/commit/05221b6c7309357c71b025818ae7ccab5ac1138e),
seed 8122026. Run the [story panel](../README.md#does-the-model-follow-a-changed-fact)
on the corresponding cal or dev artifact. Only synthetic prompts are scored.

**Counterexample** The inner-trained Record 9 changed its preference on 3 of 64
ownership edits. Only `owner-025` answered both versions correctly. Merely
reordering the introductions made it fail. Its correct-answer margins were
+0.007, +0.857 and −0.858 bits. Neither fit-trained model passed all three
contexts on any of the 128 handoffs. Single-color cases fell from 32/32 to
24/32 on those two fits. All eight regressions used the red and blue pair.

**Follow-up** Hold the introductions fixed and ask about Sam instead of
Jack. Use [ask-jack.json](ask-jack.json) with `compare-probes --panel` on
the full reports. The inner-trained Record 9 still favored purple for Sam
by 0.0004 bits. It got both assignments right when the colors moved, yet
failed to switch answers when only the question changed. These are the
same observations regrouped after seeing the failure.

**Retry** Inspect `mention-000` before changing entity memory. In its changed
context, fit-trained Record 9 favored the initial byte of blue by 2.35 bits,
trailed by 1.03 after the color and space, then trailed by 0.52 at the period.
Separate spelling and phrase preferences from ownership. Retest a proposed
fix on new objects and wording, check the unchanged facts, then measure bpb
on natural stories. These public templates alone cannot establish transfer.

Checks `test_hl_probes.CLI.test_regrouping_questions_offline_matches_a_fresh_export`,
`test_hl_probes.Contrast.test_find_the_apparent_success_that_fails_the_control`
and `test_hl_probes.StoryPanel.test_families_are_balanced_and_preserve_the_right_fact`.

### Check support before tuning word scores

**Scope** [Record 9](https://github.com/qianlihuang/hl-lm/commit/05221b6c7309357c71b025818ae7ccab5ac1138e),
same fitted model with both spectral paths disabled or enabled at inference on dev.
[Four-arm evidence](record9.json) covers 199,719 word starts. Of these, 199,326
had positive target mass on both sides, 375 had no target and 18 had no active word channel.

**Counterexample** Enabling both paths saved 6,586 final bits overall, yet cost 2,177
at repeated word starts. On supported repeats the word channel lost 3,519 bits in
group allocation and gained 236 within the group. Rank still worsened on 10,066 targets.
The same public byte predictions can also hide a missing word.

**Retry** First test support and an unchanged control. To test a repeat prior, preserve
within-group scores, use prefix-only features, and count losses on new words as well.
Compare the complete byte score. Post-hoc repeat labels are unavailable at prediction time.

Checks `test_hl_trace.Observe.test_three_faults_indistinguishable_from_byte_losses`
and `test_hl_memory.Memory.test_spectral_interaction`.

### Measure the combination

**Scope** [PR #8 head](https://github.com/qianlihuang/hl-lm/commit/c7a403f1bdd3d5eebe49954486d68f1aa0230b19)
and post-freeze development variants relative to
[Record 7](https://github.com/qianlihuang/hl-lm/commit/7182ff4346e48a64ad7fb25659f1c199c69c85c3).

**Counterexample** [Adding](pr8.json) morphology, first-mention and comma-context gains
to the PR #8 gain predicted +0.005297 bpb. The combined refit gave +0.004916,
377 fewer bits saved. The [Record 9](record9.json) inference experiment also saved
1,958 fewer bits than the sum of its two separate effects.

**Retry** Measure neither, each alone and both together on the same stories. Verify
disablement against the matching baseline. Refit when a change affects training.

Checks `test_hl_memory.Memory.test_closed_pr_controls` and
`test_hl_contrast.Attribution.test_joint_interaction_and_matching_stories`.

### Separate entity transfer from familiar spellings

**Scope** [PR #8](https://github.com/qianlihuang/hl-lm/commit/c7a403f1bdd3d5eebe49954486d68f1aa0230b19)
vs Record 7 on 1,000 additional stories and [equal-length name replacements](pr8.json).

**Counterexample** +0.003220 bpb became −0.000766 with substitutions. About 65% of
the original savings came from first mentions of the replaced names. The morphology
variant relative to PR #8 retained +0.000472 and +0.000490 respectively.

**Retry** Report both panels. To test reference resolution, swap earlier roles while
holding the target continuation fixed. Renaming also changes spelling and gender cues.

Check `test_hl_memory.Memory.test_closed_pr_controls`.

### Inspect state at the right boundary

**Scope** [PR #8](https://github.com/qianlihuang/hl-lm/commit/c7a403f1bdd3d5eebe49954486d68f1aa0230b19)
stored a previous run. [Record 9](https://github.com/qianlihuang/hl-lm/commit/05221b6c7309357c71b025818ae7ccab5ac1138e)
stores a committed word and an unfinished prefix.

**Counterexample** A space displaced the cue `named` when committing `Lily` in PR #8.
Probing `prev_word` on Record 9 fails. In the [guide](../README.md), before punctuation,
`last_lower` is `named` and `prefix` is `Lily`.

**Retry** Compare continuations from reset first. Recheck field meanings on a new revision.

Checks `test_hl_cases.Cases.test_gap_can_mask_named_cue` and
`test_hl_guide.Guide.test_name_boundary_example`.

### Select weights out of sample

**Scope** The [mixid sweep](mixid.json) around
[PR #8](https://github.com/qianlihuang/hl-lm/commit/c7a403f1bdd3d5eebe49954486d68f1aa0230b19)
had 817 additional stories for the frozen decision.

**Counterexample** Selecting on seen stories chose λ = 1.0 and worsened 0.823228 to
0.826676 bpb. Independent calibration chose 0.4 and reached 0.822697. The 0.003979
difference between choices includes avoiding a regression. The gain over λ = 0 was 0.000531.

**Retry** Fit on `inner`, choose on `cal`, refit on `fit`, and evaluate on `dev`.
Recheck the choice on a new recipe before reusing any weight.

Check `test_hl_cases.Cases.test_pr_8_mixid`.

## Earlier leads to recheck

[Record 7](https://github.com/qianlihuang/hl-lm/pull/7) separated within-story
recurrence from corpus frequency and discounted overlapping cache, topic and
skip-pair evidence. Class fallback helped on missing exact pairs. Larger or
directional class tables, merging names into skip pairs, and always-on class pairs
had poor trade-offs in that search. Re-estimate the affected bits and compare
fallback-only against always-on in the current model before reviving those ideas.
