# Progress

## Session 0: set up and audit. Done 2026-12-16, branch `experiment-plan`, not pushed

- Testbed copied unchanged into `experiments/psd`, then its paths, lint and tests set up. 7 tests pass, 7 strict xfails.
- `DESIGN.md`, `DECISIONS.md`, `CLAUDE.md` and `requirements.lock` written. `ruff`, `pyright` and `gh` installed.
- `pyright-lsp` and `context7` are enabled in `.claude/settings.json`; they load in the next conversation.
- Old pilot finished on 2026-11-13. Only Countdown moved (0.17-0.19 to 0.64-0.72). Mean MATH and code gain per
  block was at most 0.014, about the size of the evaluation noise (`free_*_s0`, selection set, agreement reward).

## Gaps found, by the session that should close them

- **1, first:** a program can forge a pass; Countdown accepts invalid equations; correct programs with module-level
  loops fail. Fix, remove the xfails, and state which old scores could change.
- **1:** the mixed-correctness share is exact only in the `main_ctrl_*` runs (ground-truth reward):
  `informative x kept / prompts`. Other runs log mixed *agreement* reward, and no answers were saved.
- **1:** one near-duplicate across MATH pool and test (pool/190, test/395); 6 duplicate Countdown pool items.
- **2:** the loss divides by tokens of informative groups only, but the thesis equation uses all answer tokens. Pick one
  before comparing reward, KL and their sum. TRL's `generalized_jsd_loss` covers both KL directions for the test.
- **3:** no true resume (the thesis says resuming was verified; only starting from a checkpoint exists). The pre-filter
  must go for KL. Entropy, KL and mixed-group share are not logged. No collapse guard.
- **4:** no shared selector state restore; D3-MOPD, domain-only and the literature bandits do not exist.
- **5:** the old bootstrap uses 3 seeds, picks the best single teacher on the test set, and has no Holm correction.
- **9:** the SFT baseline trains on at most 266 distinct prompts per domain out of 783 bought, so it was handicapped.
- **10:** duplicated: modal answer (5 places), greedy evaluation (2), branch loading (2), GPU scheduler (2).

## Next: session 1

Ready. No GPU needed. Start with the checker fixes, then the monitor split (see D-004).

## Open questions for Ansel

1. H3's decision rule: the plan only says to report full minus domain-only. Needed before session 5 codes the rules.
2. GPU-hours: the plan totals 282, thesis Chapter 5 says 210. Is 282 approved?
3. Where does the 0.028 smallest detectable gap come from? No derivation is in the repo.
4. The weight λ in the "sum" baseline: needed before session 7.
