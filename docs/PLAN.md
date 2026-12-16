# PLAN: provider-selective distillation, from checks to final report

You are building and running the experiments of my final-year thesis. Work through the sessions below in order, **one session per conversation**. I start each with: `Run session N of docs/PLAN.md`.

## The idea in five lines

A Qwen2.5-1.5B-Instruct student (LoRA) learns Countdown, MATH and code. A bandit selector picks an **arm** = (signal, domain) per block. Signals are white-box teachers Qwen2.5-3B, 7B, Coder-7B, or **reward only** (GRPO on ground truth, no teacher). Each round uses one signal, never a sum. The claim to test: choosing the *teacher* from measured accuracy gain adds something beyond choosing the *domain*, which D3-MOPD (arXiv 2608.24987) already does.

## Rules for every session

1. **Start** by reading only `CLAUDE.md`, `docs/DESIGN.md`, `docs/PROGRESS.md` and this session's section. Use subagents for wide searches and long logs; never print a full log or data file.
2. **Budget:** stay under 150k tokens. If the session looks like passing about 120k, stop at the next green test, hand over as in rule 5, and tell me to continue in a new conversation.
3. **Code:** reuse what exists before adding. Small typed functions, one config dataclass, no dead flags, no copied blocks, comments only for *why*. Write the test first for maths and statistics. Run `ruff` and `pytest` before each commit.
4. **Record decisions as you make them** in `docs/DECISIONS.md`: options, choice, reason, evidence (test, run or paper), what would change it. Four lines each. Include failures and reversals. The final report is built from this file, so a missing entry is lost.
5. **Finish:** tests green, `/code-review` on the diff and fix real bugs, commit on a branch, update `docs/PROGRESS.md` (done, next, open questions, under 40 lines), then stop.
6. **Ask me first** before: any GPU job over 1 GPU-hour (state hours and what it decides), pushing, deleting data or checkpoints, or changing a hypothesis or decision rule. Shared server: at most two idle GPUs, and touch only our own processes.
7. Never tune on the test set. Never report a number without its run ID. Checkpoints, caches, logs and tokens stay out of git.

## Sessions

Token figures are planning estimates, including about 20k of fixed overhead. GPU figures come from Chapter 5 of the thesis.

| # | Session | Tokens | GPU-h |
|---|---|---|---|
| 0 | Set up and audit | 80k | 0 |
| 1 | Data splits and old logs | 70k | 0 |
| 2 | Losses | 90k | <1 |
| 3 | Training loop | 120k | <1 |
| 4 | Selectors and baselines | 110k | 0 |
| 5 | Evaluation, statistics, branching | 100k | 0 |
| 6 | Teacher checks and pilot | 70k | 22 |
| 7 | Experiment 1: objective | 60k | 40 |
| 8 | Experiments 2 and 3: progress, H1, H2 | 80k | 70 |
| 9 | Experiments 4 to 6: H3, H4, external check | 80k | 150 |
| 10 | Clean up | 100k | <1 |
| 11 | Thesis update and final report | 120k | 0 |

### 0. Set up and audit
- The testbed (training loop, selectors, checkers, sandbox, job queue, decision log) is **not in the thesis repo**; that repo holds only `experiments/ctkd_vs_gkd`. Ask me for its path. If it cannot be found, stop: the plan changes.
- Read thesis Chapters 3 and 5 once (about 12k tokens) and condense them into `docs/DESIGN.md` (under 150 lines): equations, splits, config, hypotheses, decision rules. Later sessions read that, not the thesis.
- Write a `CLAUDE.md` under 60 lines: commands, layout, the traps found. Create `PROGRESS.md` and `DECISIONS.md`; import the old decision log's key entries.
- Map the code, run the existing tests, list gaps and duplication. Pin the environment.
- Tools: propose, then install at project scope after I agree: `pyright-lsp` (type errors) and `context7` (current TRL, vLLM and PEFT docs) from `claude-plugins-official`. Use `gh` for GitHub. Skip Hugging Face's `huggingface-llm-trainer` skill, which targets their paid cloud jobs and not our server.
- **Ask me:** has my supervisor agreed to the reward-only arm? Is the old pilot (agreement reward) queued or running?

### 1. Data splits and old logs
- Add a 500-item **monitor** set per domain, disjoint from pool, selection and test. Learning curves use it; selectors never see it. Test disjointness by content hash.
- From the preliminary logs, compute the share of MATH and code prompts whose 8 answers were neither all right nor all wrong, and response length over time.
- Done when: the splits are frozen with hashes, and `PROGRESS.md` says whether sparse reward explains the flat MATH and code curves.

### 2. Losses
- Implement reward-only (existing GRPO term), forward KL, reverse KL, and their weighted sum (baseline only) behind one interface.
- Traps: confirm each model's logit width and slice all to the shared tokenizer vocabulary before softmax (padding rows can differ between sizes); mask prompt and padding; compute in chunks; no gradient through the teacher.
- Tests: hand-computed toy case; KL(p,p)=0; gradient check; agreement with TRL's GKD loss on a fixed batch in both directions.

### 3. Training loop
- One round: draw prompts, sample 8 answers, apply the arm's signal, take one step. Keep one optimiser state across arms. Load only the teachers in use.
- Log per round: arm, loss, KL, reward, share of mixed groups, mean length, share truncated, entropy, time. Evaluate at fixed rounds and at the **last** round, never the best checkpoint.
- Config (pilot): 100 prompts x 8 answers, temperature 1, 1,024 tokens, 100 rounds, blocks of 5, AdamW, LR 2e-5 and 1e-4, LoRA rank 16, alpha 32.
- Done when: a 3-round smoke run resumes from a checkpoint with the same result, and stops with a clear error on length collapse or runaway.

### 4. Selectors and baselines
- One `Selector` interface (`choose`, `update`). Main: learned gain per round (shrunk to domain mean, discount 0.9, exploration 0.1). Needed for claims: **domain-only**, uniform, best single teacher, best teacher then reward. Secondary: D3-MOPD rule, weak-to-strong, learning-curve slope, advantage size.
- D3-MOPD needs a KL for domains not being trained. Measure it on a small fixed prompt set each block, and log that as a decision.
- Test each on a CPU simulator with known best arms; check that no selector can read the monitor or test sets.

### 5. Evaluation, statistics, branching
- Greedy decoding for student **and** teachers on the same items. Paired bootstrap over seeds and items, t interval over seeds, Holm correction, mean utility over training.
- Branch driver: from shared checkpoints, train each arm briefly and record accuracy gain *and* KL drop, then their rank correlation.
- Tests: simulated data with no effect gives about 5% false positives; a planted effect is found.
- Code the decision rules now, before results exist.

### 6. Teacher checks and pilot
- Teacher checks: top-16 token overlap with the student, KL per token, rescue rate from wrong prefixes, greedy test accuracy.
- Pilot, **ground-truth reward**: uniform and domain selector, two learning rates, one seed.
- Gate: if no domain gains more than twice the evaluation noise per block, lengthen blocks first. If all teachers look alike or unhelpful, propose a specialist trained from the student itself.

### 7. Experiment 1: objective
- Countdown and MATH, 7B teacher: reward only, forward KL, reverse KL, sum, teacher then reward.
- Gate: keep one-signal-per-round if the sequence is at least as good as the sum. If the teacher alone adds nothing on either domain, change the teachers before session 8.

### 8. Experiments 2 and 3
- Does MATH or code move by more than the 95% interval? If not, one try with a larger student.
- Branches for H1 and H2: support needs a two-way reversal between teachers after Holm. A change of leader alone is not evidence. Keep at most two teachers.

### 9. Experiments 4 to 6
- Five conditions x five seeds: full selector, domain-only, uniform, best single teacher, best teacher then reward. Then H4 and the external maths check. Include tuned SFT on verified answers.
- Report full minus domain-only with its interval whatever it shows. About 0.028 utility is the smallest gap five seeds can reliably detect; call smaller ones unresolved, not equal.

### 10. Clean up
- First tag the commit that produced the results. Then remove dead code, unused configs, stale scripts and duplicate helpers; run `/simplify`; unify names; write a README that takes a new reader from install to one reproduced figure.
- List data and checkpoints that could go, and wait for my yes.
- Done when: tests pass and a fixed-seed smoke run matches the tag. If it differs, undo the change that caused it.

### 11. Thesis update and final report
- Fill in the results and limitations chapters from saved result files. Verify every number by script. Search arXiv again for new rivals. Fix the unused `CHECK` entries in `cite.bib`, and flag `brown_opd_ceiling_2025`, which has no link.
- Write `docs/FINAL_REPORT.md` for an undergraduate reader, from `DECISIONS.md`, `PROGRESS.md` and git history, not from memory:
  1. What was built, session by session, with the file map.
  2. Every decision: the options, why this one, the evidence, and whether it held up.
  3. What failed or was reversed, and what it taught us.
  4. Result for each hypothesis: supported, not supported or unresolved.
  5. What an examiner will attack, with the best answer.
  6. How to reproduce it.
- Where the record gives no reason for a decision, write "reason not recorded". Do not invent one.
