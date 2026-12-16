# DESIGN: what is being built and how it will be judged

Condensed from thesis Chapters 3 and 5 (`chapters/implementation.tex`, `chapters/plan.tex`) and `docs/PLAN.md`.
**Where they disagree, the plan wins**, and the difference is listed in section 9. Read this, not the thesis.

## 1. Setting

- Student `π_θ`: Qwen2.5-1.5B-Instruct + LoRA. Domains `d`: `countdown3`, `math`, `kodcode` (folder names).
- Signals `k`: white-box teachers `qwen3b`, `qwen7b`, `coder7b`, or `reward` (GRPO on ground truth, no teacher).
- Arm `a = (k, d)`: 4 x 3 = 12 arms. Utility `U` = mean of the three domains' accuracies.
- Question: given several teachers and domains, whom should the student ask, about what, and when?
- Claim: choosing the *teacher* from measured gain adds something beyond choosing the *domain*.

## 2. One run

Evaluate on selection. Then, until T rounds: the selector picks an arm; L rounds are trained on it; evaluate on
selection; `update(arm, before, after)`. One round: next b prompts of d, G sampled answers each, one gradient step
on that arm's signal only. Final evaluation is at the last round, never at the best checkpoint.

## 3. Losses

Student `π`, teacher `p_k`, answer `y_{i,g}` (prompt i, sample g), `N` = answer tokens in the batch.

- Reward: `r = 1` if correct, else 0. `A_{i,g} = (r - mean_h r) / (std_h r + ε)`, and 0 if the group's rewards are equal.
- Reward-only: `L_PG = -(1/N) Σ_{i,g} A_{i,g} Σ_j log π(y_j | x, y_<j)`. One step per batch, so the ratio is 1 and no clipping applies.
- Reverse KL: `L_RKL = (1/N) Σ_{i,g,j} KL(π(·|x,y_<j) || p_k(·|x,y_<j))`.
- Forward KL: `L_FKL = (1/N) Σ_{i,g,j} KL(p_k || π)`, on the same student-sampled tokens.
- Sum (baseline only): `L_PG + λ L_KD`. λ is not fixed yet.
- A binary-reward group is informative with probability `1 - p^G - (1-p)^G`: 0.22 at p = 0.03, G = 8.
- KL is dense, so **every** answer counts. Reward-only uses only groups with mixed rewards.

Logit widths (from each `config.json`): student and 3B 151,936; 7B and Coder-7B 152,064. Slice to the shared
tokenizer vocabulary before softmax.

## 4. Data

| Domain | Source | Filter |
|---|---|---|
| `countdown3` | Countdown-Task-GOLD | 3 numbers; pool from train config, selection and test from test config |
| `math` | MATH (Hendrycks) | levels 3-5; pool and selection from train split, test from test split |
| `kodcode` | KodCode-V1 | one function, medium or hard, reference passes in the sandbox |

Per domain: pool 2,000 (training), selection 500 (selector feedback only), test 500 (final results only) and
**monitor** 500 (learning curves only; selectors never see it), drawn from the same source as selection. Hashes are in
`experiments/psd/splits.json`. `load()` skips the items in `excluded.json`; sizes after that are in D-008.

Canonical answers: Countdown = value of the expression if it uses exactly the given numbers; MATH = Math-Verify
normal form of the last `\boxed{}`; code = outputs on the test inputs. Correctness is a separate check.

## 5. Starting points

| Model | Countdown | MATH | Code |
|---|---|---|---|
| Student, greedy | 0.208 | 0.474 | 0.396 |
| Qwen2.5-3B, majority of 4 | 0.538 | 0.690 | 0.462 |
| Qwen2.5-7B, majority of 4 | 0.810 | 0.750 | 0.580 |
| Coder-7B, majority of 4 | 0.620 | 0.678 | 0.612 |

Selection set, thesis Table 3.2. The teacher figures are **not comparable** with the student's: session 6 measures
teachers greedily on the same items.

## 6. Configuration (pilot)

| Setting | Value |
|---|---|
| Prompts b, answers G | 100, 8 |
| Temperature, top-p, max tokens | 1.0, 1.0, 1,024 |
| Rounds T, block L | 100, 5 |
| Optimiser | AdamW, no weight decay, gradient clip 1.0, constant LR 2e-5 and 1e-4 |
| LoRA | rank 16, alpha 32, dropout 0, all linear layers |
| Selection evaluation | 500 per domain, greedy, every block |
| Seeds | 1 for the pilot, 5 for the main comparison |

Same run seed gives the same prompt order and sampling seeds across conditions (common random numbers).

## 7. Selectors

**Main: learned gain per round** (`efficiency` in code). After n rounds on (k, d): `o = (α_d_after - α_d_before) / n`.

- `g_d = (n0 g0 + Σ_{blocks on d} o) / (n0 + N_d)`
- `g_{k,d} = (m0 g_d + Σ_{blocks on (k,d)} o) / (m0 + N_{k,d})`
- All sums and counts are multiplied by γ = 0.9 after every block. Play the argmax; with probability 0.1 a random arm.
- `g0 = 0.025` per round (optimistic), `n0 = m0 = 1`.

**Needed for the claims:** domain-only (same rule, teacher not chosen by gain), uniform, best single teacher, best
teacher then reward. **Secondary:** D3-MOPD rule, weak-to-strong, learning-curve slope, advantage size. Also SFT.

**D3-MOPD** (arXiv 2608.24987v2, read 2026-12-16). It adapts the domain mixture only; each domain has one fixed
teacher. For domain d with reverse KL smoothed by an EMA:
- gap `KL_d(t) / KL_d(0)`, where `KL_d(0)` is the mean of the first S0 = 5 values;
- velocity `v_d = max(0, -(1/R) Σ_{i<R} relative KL change over window i)`, W = 10 steps, R = 3;
- score `s_d = gap x velocity`, divided by the largest (all zero gives the uniform mixture);
- mixture `p_d = ε + (1 - Dε) softmax(s_d / T)`, T = 0.5, ε = 0.10, batch jitter 0.30, updated every 10 steps.
- It mixes domains *within* a batch and runs 256 steps. Ours uses one domain per block for 100 rounds, so W and R
  need rescaling, and KL for untrained domains must be measured separately.

## 8. Hypotheses and decision rules

| | Hypothesis | Supported if |
|---|---|---|
| H1 | At a fixed student state, the best teacher differs across domains | at some checkpoint, a **two-way reversal** between two teachers across two domains, both paired intervals excluding zero after Holm |
| H2 | Within a domain, the best teacher changes during training | the same two-way reversal between two checkpoints |
| H3 | Adaptivity pays | see open question in section 9 |
| H4 | Several teachers beat the best single one, and can pass the teachers | the several-teacher student exceeds the best single-teacher student on test utility, paired interval excluding zero |

A change of leader alone is not evidence. Intervals: paired bootstrap over seeds and items, plus a t interval over
seeds; Holm across the family. Gaps under about 0.028 utility with five seeds are **unresolved**, not equal.

Gates:
- **Pilot (s6):** if no domain gains more than twice the evaluation noise per block, lengthen blocks first. If the
  teachers look alike or unhelpful, propose a specialist trained from the student.
- **Experiment 1 (s7):** keep one signal per round if teacher-then-reward is at least as good as the sum. If the
  teacher alone adds nothing on Countdown or MATH, change teachers before session 8.
- **Experiment 2 (s8):** MATH or code must move by more than the 95% interval; if not, one try with a larger student.

## 9. Plan against thesis

| Topic | Thesis | Plan (in force) |
|---|---|---|
| Update | reward + λ x reverse KL every round | one signal per round; the sum is a baseline |
| Arms | 3 teachers x 3 domains | adds `reward` as a fourth signal |
| Learning curves | drawn on selection | drawn on the monitor set |
| Seeds | 3 | 5 |
| H1, H2 rule | best teacher differs, intervals exclude zero | two-way reversal after Holm |
| H3 rule | reaches best fixed curriculum's final utility in fewer prompts | **not stated**; plan only says to report full minus domain-only |
| GPU-hours | 20 + 40 + 40 + 100 + 10 = 210 | 22 + 40 + 70 + 150 = 282 |
| Old pilot | "queued" | finished 2026-11-13 |
