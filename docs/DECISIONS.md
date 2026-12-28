# Decision log

Four lines per entry: options, choice and reason, evidence, what would change it. Newest section last.
`P-` entries are imported from the preliminary study (`~/fyp/STEP5_DECISIONS.md`, status as of October 2026).

## Imported from the preliminary study

**P-01 Domains** (2026-10-10). Status: in force.
- Options: GSM8K, MBPP, 4-number Countdown; or MATH levels 3-5, KodCode medium+hard, 3-number Countdown.
- Choice: the second set. GSM8K was saturated, MBPP has 974 problems, and 4-number Countdown is nearly unlearnable.
- Evidence: teachers 94-97% on GSM8K; 4-number puzzles 0.8% student accuracy, 6% informative groups (screen, 200 prompts).
- Would change it: no progress on MATH or code in session 8, even with a larger student.

**P-02 Teacher pool.** Status: **reversed** on 2026-11-13 to Qwen-only.
- Options: Phi-4, Qwen-7B, Coder-7B, Qwen-3B, Phi-4-mini, degraded Phi-4; or the three Qwen models only.
- Choice: first six, then Qwen-3B, 7B and Coder-7B, because token-level KL needs a shared tokenizer.
- Evidence: screen; cross-tokenizer distillation recovered far less in the motivating experiment (thesis Chapter 3).
- Would change it: session 6 finding the three too alike or unhelpful.

**P-03 Reward (old D1).** Status: **reversed** on 2026-11-13 to ground truth.
- Options: majority match, vote share, normalised vote share, ground truth.
- Choice: normalised vote share, for the black-box setting. Replaced when the problem became white-box.
- Evidence: signal per batch equal to or above ground truth on MATH and code, below it on Countdown (screen).
- Would change it: nothing in the current plan uses agreement reward.

**P-04 Degraded teacher (old D2).** Status: dropped with the Phi models.
- Options: corrupt per response or per prompt, at 0.3 or 0.5.
- Choice: per prompt at 0.3, as a validity check, because majority voting hides per-response corruption.
- Evidence: measured ceilings matched (1-p)M. Later found: 45 of 614 "corrupted" KodCode prompts kept their old answer.
- Would change it: a need for a known-bad teacher in the white-box setting.

**P-05 Selector (old D3).** Status: **reversed** twice, now learned gain per round.
- Options: headroom per cost; headroom x learned efficiency; discounted Thompson sampling; learned gain per round.
- Choice: learned gain per round. Headroom predicted progress badly, and without a budget price has no role.
- Evidence: the pilot's headroom selector spent 320 of 400 rounds stuck on MATH; H3 was not supported
  (`test_main_headroomL_*` minus `test_main_static_qwen7b_*` = +0.007 [-0.011, +0.026]).
- Would change it: session 4's simulator or session 9's domain-only comparison.

**P-06 Budget (old D4).** Status: **reversed** on 2026-11-13; runs are now a fixed number of rounds.
- Options: query budget 2,400; or no budget and 100 rounds of 100 prompts.
- Choice: no budget, after feedback on the interim report reframed the work as curriculum learning.
- Evidence: not an empirical decision.
- Would change it: a return to the black-box, priced setting.

**P-07 Warm start (old D5).** Status: in force.
- Options: SFT warm start; or none, with 3-number Countdown.
- Choice: none, because SFT traces would add another teacher and confound teacher choice.
- Evidence: Countdown rose from 0.17-0.19 to 0.64-0.72 without it in all four `free_*` runs (selection set, one seed).
- Would change it: reward-only stalling on Countdown.

**P-08 Learning rate.** Status: open again, both rates are in the session 6 pilot.
- Options: 2e-5 or 1e-4.
- Choice: 2e-5 at 8 prompts per round. At 100 prompts per round 1e-4 was faster but less stable.
- Evidence: `free_eff_lr1e4_s0` against `free_eff_s0`, one seed each, agreement reward.
- Would change it: the session 6 pilot with ground-truth reward.

## Session 0 (2026-12-16)

**D-001 Where the code lives.** Reverses the October choice to keep it out of this repo.
- Options: a local repo in `~/fyp/psd`; or `experiments/psd` here.
- Choice: `experiments/psd`, decided by Ansel. One history for code and thesis; the original is frozen.
- Evidence: scanned for tokens and passwords, none found. The first commit is a verbatim copy.
- Would change it: a need to publish the thesis without the code.

**D-002 Reward-only arm.** Settled.
- Options: teachers only; or teachers plus a reward-only signal.
- Choice: include it. The supervisor has agreed (Ansel, 2026-12-16).
- Evidence: not an empirical decision.
- Would change it: experiment 1 showing reward-only adds nothing after a teacher.

**D-003 Checker bugs: pin now, fix before training.**
- Options: fix in session 0; or record them as strict expected-failure tests and fix next.
- Choice: pin them. Session 0 is an audit, and changing a checker changes the meaning of old scores.
- Evidence: `tests/test_tasks.py`. Old Countdown results look safe: none of 8,682 correct answers uses these forms.
  No cached teacher program prints the result tag. Student programs in old runs were not saved, so they are unchecked. Ground-truth reward gives the student a reason to find them.
- Would change it: nothing; no ground-truth run starts while these tests still xfail.

**D-004 Add the monitor split beside the old splits.**
- Options: rebuild all splits with a fourth part; or draw monitor from unused items.
- Choice: unused items. Ids are positional, so a rebuild would break the cache and the old comparisons.
- Evidence: unused items: Countdown 3,862, MATH 3,078 (train), KodCode about 62,000 before the reference check.
- Would change it: a content overlap that cannot be removed item by item.

**D-005 The central contrast with D3-MOPD holds.**
- Options: trust the plan's description; or read the paper.
- Choice: read it (arXiv 2608.24987v2). It adapts the domain mixture from KL, with one fixed teacher per domain.
- Evidence: its Equations 1 to 6 and Table 3, copied into `DESIGN.md` section 7. The thesis does not cite it yet.
- Would change it: a later version, or a rival that also chooses the teacher (searched again in session 11).

**D-006 Lint scope.**
- Options: lint everything; or leave out the finished screening and analysis scripts.
- Choice: leave those out. They are a record and go in session 10; cleaning them now risks altering it.
- Evidence: most of their warnings are style, and `ca_analysis/paired.py` runs another script with `exec`.
- Would change it: reusing one of them, which then joins the linted set.

## Session 1 (2026-12-16)

**D-007 Code checker: the program and its tests run in separate sandboxes.** Closes D-003, whose seven bugs are fixed.
- Options: harden the shared process (secret result tag, blocked names); or a second sandbox that returns plain data only.
- Choice: two sandboxes. A shared process can always be patched by the program; a pipe carrying plain values cannot.
- Evidence: 10 attacks fail in `tests/test_tasks.py`. References: 2,947 of 3,000 pass both checkers, 52 only the old.
  39,100 saved code answers rescored: 181 lost, 128 gained, no run moves by over 0.9 points. Countdown and MATH: 0 changes in 76,600.
  Correction to D-003: evaluation answers *were* saved (`test_*`, `ckpteval_*`), and none had forged a pass. Costs about 40% more scoring time.
- Would change it: a domain whose tests need mocks, files in memory or returned objects.

**D-008 Skip 67 items at load time; leave the split files alone.**
- Options: keep them; edit the files; or list their ids in `excluded.json`, which `load()` skips.
- Choice: the list. Ids and cached answers stay valid. No model result was used to choose the items.
- Evidence: 54 code items whose reference fails the new judge, 12 whose test passes a program that only returns `None`
  (free reward), and `math/pool/190`, a copy of `math/test/395`. Code is now pool 1,962, selection 488, test 484;
  MATH pool 1,999. Prompt order per seed stays that of the old runs, with these items skipped (D-012).
- Would change it: a judge that can handle mocks.

**D-009 Monitor split: 500 unused items per domain, from the same source as selection.**
- Options: unused training rows for every domain; or each domain's selection source.
- Choice: the selection source, so both curves are comparable. For MATH that is the train split.
- Evidence: `tests/test_splits.py` checks file hashes (`splits.json`) and that no problem, compared by content, is in two splits.
  The refactored builder reproduces the old Countdown and MATH files byte for byte.
- Would change it: a duplicate that the content key misses. About 15 MATH pool items are near-copies (70% shared
  8-word runs) of selection or test items, a property of MATH itself; they stay.

**D-010 Sparse reward does not explain the flat MATH and code curves.**
- Options: sparse reward; or another cause (too little training, or a gain that greedy decoding does not show).
- Choice: rule sparsity out as the main cause. Keep KL on the plan, but not with "reward is too sparse" as the reason.
- Evidence: `report/analyze_sparsity.py` on `ctrl_corr_s0`, `main_ctrl_s0-2` (ground truth, 8 prompts a round). Mixed prompts, first to last third:
  MATH 0.55 to 0.48, code 0.46 to 0.45, Countdown 0.40 to 0.68. Countdown began with the *least* signal and rose.
  Greedy test gain (`test_main_ctrl_s0-2`): MATH -0.009 [-0.043, 0.025], code +0.016 [-0.015, 0.047], Countdown +0.393.
  Sampled accuracy did rise: MATH 0.39 to 0.45, code 0.22 to 0.30. Likely the student became surer of answers it
  already preferred. That is a reading, not a test: entropy was not logged.
- Would change it: session 6 showing entropy steady while sampled accuracy rises, or more prompts per round moving greedy accuracy.

**D-011 White-box training is already the plan; there is no black-box fallback to leave.**
- Options: treat white-box distillation as a fallback; or as the main route.
- Choice: main route. Ansel is open to it (2026-12-16), and P-02 and P-03 already moved to it. All black-box results are old.
- Evidence: not an empirical decision. D-010 makes the KL test on MATH and code (session 7) the one that matters most.
- Would change it: session 7 finding that a teacher's KL adds nothing on either domain.

**D-012 Review fixes to the sandbox, the cached answers and the prompt order; the working folder stays shared.**
- Options for the working folder `/tmp/w`: give judge and worker one each; or keep one shared.
- Choice: shared. Each sandbox has its own `/tmp`, and all writes go to one host folder that `run_code` measures
  every 0.2 s: past 64 MB or 10,000 files both are killed and every test fails. bwrap 0.6.1 cannot cap a tmpfs, so
  `/dev` and the hidden folders are read-only, and `prlimit --fsize` caps a single file. Also fixed: a missing name is an
  `AttributeError`, so `hasattr` and `from solution import x` work; in-place changes to deque, bytearray and dict
  subclasses, and to keyword arguments, reach the tests; a timeout or crash records `EXC:Broken` in the canonical
  answer, as the old runner recorded the exception; a test file naming a Windows-only module no longer crashes the judge.
  `Provider` skips excluded ids, so headroom ceilings use the same items as `load()`. `train.py` shuffles the pool with
  excluded ids still in and skips them when drawing, so order and pointer match the old runs.
- Evidence: separate folders failed 88 reference solutions (85 on kept items: tests write a file for the program
  or read one it writes). Every reference of the four KodCode splits, run through the old and new sandbox: no
  kept item changed in a repeat run (items that failed once under load average 36-63 passed 5 of 5 alone);
  `kodcode/pool/750` and `kodcode/selection/308`, both excluded, now pass. Time for 3,500 items 50 s against 48 s.
- Would change it: a test that compares two files in `/tmp/w`, which the program could write alike. CLAUDE.md
  forbids sharing a *folder of tests*; the tests themselves never enter `/tmp/w`, but this is the remaining shared surface.

**D-013 Remove the black-box screening tooling and the old domains before pushing; leave the rewrites to their sessions.**
- Options: clean up now, on Ansel's request (2026-12-28); or wait for session 10 as the plan says.
- Choice: now, but only code no later session uses: screening and pilot scripts, job lists, `degrade.py`, the GSM8K,
  MBPP and 4-number Countdown builders and checkers. All stay in tag `testbed-original`. The figure scripts and
  `analyze_sparsity.py` moved to `report/`. `DOMAINS` and the modal answer now live in `tasks.py` only.
  `train.py`, `arm_selectors.py` and `providers.py` were left alone: sessions 2-4 rewrite them.
- Evidence: rebuilt Countdown and MATH splits, monitor included, match `splits.json` byte for byte; 20,000 saved
  Countdown and MATH answers score the same before and after; 3,000 code answers too, except canonical answers of
  programs whose output is random or hash-ordered, which differ between any two runs. `analyze_sparsity.py` reproduces
  `runs/sparsity_s1.json`; the four thesis figures regenerate.
- Would change it: a later session needing GSM8K or MBPP; restore them from the tag.
