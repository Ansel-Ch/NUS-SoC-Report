# Progress

## Review fixes and clean-up. Done 2026-12-28, branch `experiment-plan`

- Sandbox, cached answers and prompt order fixed after review (D-012). Program and tests still share `/tmp/w`,
  which 85 kept code items need: Ansel to decide. Old screening tooling and old domains removed (D-013). 52 tests pass.
- Not fixed: random or hash-ordered programs give different canonical answers between runs (`-I` drops `PYTHONHASHSEED`).

## Session 1: data splits and old logs. Done 2026-12-16 (session 0, set-up and audit, same day)

- **Does sparse reward explain the flat MATH and code curves? No.** With ground-truth reward, 44-55% of their prompts
  had mixed answers throughout. Countdown started at 40% and still rose (D-010, `report/analyze_sparsity.py`).
- What did happen: *sampled* accuracy rose (code 0.22 to 0.30) while *greedy* accuracy stayed flat.
- Length: MATH flat at 600 tokens, 10-12% cut off at 1,024. Code flat at 305-318 under ground truth, but 264 to 183 under agreement
  reward. Countdown 240 to 362. At LR 1e-4 and 8 prompts a round it collapsed to 36 tokens (`lr1e-4_countdown3`).
- Checkers fixed, no expected failures left. Old conclusions stand: no run moves by over 0.9 points on code (D-007).
- Monitor split added; all 12 split files frozen by hash. 67 items are skipped at load (D-008).

## Gaps found, by the session that should close them

- **2:** the loss divides by tokens of informative groups only, but the thesis equation uses all answer tokens. Pick one
  before comparing reward, KL and their sum. TRL's `generalized_jsd_loss` covers both KL directions for the test.
- **3:** no true resume. The pre-filter must go for KL. No collapse guard. Log entropy, KL, mixed-group share, and
  sampled next to greedy accuracy: D-010 cannot be settled without them. `train.py` does not read the monitor split yet.
- **4:** no shared selector state restore; D3-MOPD, domain-only and the literature bandits do not exist.
- **5:** the old bootstrap uses 3 seeds, picks the best single teacher on the test set, and has no Holm correction.
- **9:** the SFT baseline trains on at most 266 distinct prompts per domain out of 783 bought, so it was handicapped.
- **10:** duplicated: greedy evaluation (2), branch loading (2). Modal answer and GPU scheduler done (D-013).
- **11:** the thesis says resuming was verified and gives 500 code test items; now 484.

## Next: session 2 (losses)

Ready. Under 1 GPU-hour. Start with the normalisation choice above.

## Open questions for Ansel

1. H3's decision rule: the plan only says to report full minus domain-only. Needed before session 5 codes the rules.
2. GPU-hours: the plan totals 282, thesis Chapter 5 says 210. Is 282 approved?
3. Where does the 0.028 smallest detectable gap come from? No derivation is in the repo.
4. The weight λ in the "sum" baseline: needed before session 7.
