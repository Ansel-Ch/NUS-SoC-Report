"""Provider-selective black-box on-policy distillation: the round loop.

Round: the current arm (k, d) supplies b pool prompts of domain d; the student samples G rollouts per
prompt (vLLM with the live LoRA adapter); prompts whose G canonical answers are all identical are
skipped before the provider is queried (no charge, no gradient); the remaining prompts are charged
c_k each and rewarded against provider k's cached answers; one GRPO step on the LoRA adapter.
Rounds come in blocks that share an arm; after each block the student is evaluated (greedy) on a
fixed selection subsample of every domain and the selector is updated.

Ground truth is used only for (a) selection-set evaluation, (b) the provider-free control
(--reward corr), and (c) diagnostics logged as diag_* that no decision reads.

Usage:
  python train.py --run hr_s0 --selector headroom --seed 0
  python train.py --run ctrl_s0 --reward corr --max_rounds 200
  python train.py --run br_x --init_from $FYP/runs/hr_s0/ckpt_050 --selector fixed --arm phi4:math \
                  --max_rounds 20 --budget 1e9
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import random
import shutil
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from providers import POOL, PRICES, REWARDS, Provider
from arm_selectors import SELECTORS
from tasks import DOMAINS, evaluate_pair, load

FYP = os.environ["FYP"]


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="output dir under $FYP/runs")
    ap.add_argument("--student", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--selector", default="headroom", choices=sorted(SELECTORS))
    ap.add_argument("--provider", help="--selector static: the provider")
    ap.add_argument("--arm", help="--selector fixed: provider:domain")
    ap.add_argument("--providers", nargs="+", default=list(POOL))
    ap.add_argument("--domains", nargs="+", default=list(DOMAINS))
    ap.add_argument("--reward", default="norm", choices=["norm", "maj", "corr"])
    ap.add_argument("--budget", type=float, default=2400, help="<= 0: no budget, stop at --max_rounds")
    ap.add_argument("--max_rounds", type=int, default=400)
    ap.add_argument("--block", type=int, default=10, help="rounds per arm decision / evaluation")
    ap.add_argument("--b", type=int, default=8, help="prompts per round")
    ap.add_argument("--G", type=int, default=8, help="rollouts per prompt")
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--micro_batch", type=int, default=4)
    ap.add_argument("--eval_n", type=int, default=128, help="selection prompts per domain per block eval")
    ap.add_argument("--final_eval_n", type=int, default=500)
    ap.add_argument("--checkpoints", type=float, nargs="*", default=[0.25, 0.5, 0.75])
    ap.add_argument("--init_from", help="checkpoint dir to start from (branch sweep)")
    ap.add_argument("--no_prefilter", action="store_true")
    ap.add_argument("--kv_gib", type=float, default=8.0, help="vLLM KV cache (fixed, skips profiling)")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def sub_seed(*parts):
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


class Run:
    def __init__(self, args):
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from vllm import LLM

        self.args = a = args
        self.dir = f"{FYP}/runs/{a.run}"
        os.makedirs(self.dir, exist_ok=False)
        json.dump(vars(a), open(f"{self.dir}/config.json", "w"), indent=1)
        if a.budget <= 0:
            a.budget = float("inf")  # budget-free: spend is still logged, nothing is refused
        self.log = open(f"{self.dir}/log.jsonl", "a")
        random.seed(a.seed)
        np.random.seed(a.seed)
        torch.manual_seed(a.seed)
        self.pool = ProcessPoolExecutor(64, mp_context=mp.get_context("spawn"))  # one worker per rollout (b*G=64)

        # data: pool prompts in a seeded order per domain; fixed selection subsample for block evals
        self.items = {d: {it["id"]: it for it in load(d, "pool")} for d in a.domains}
        self.order = {}
        self.ptr = {d: 0 for d in a.domains}
        for d in a.domains:
            # Shuffled with the excluded items still in, which `next_prompts` then skips: the order and the
            # pointer stay those of runs from before the exclusions (D-012).
            ids = sorted(it["id"] for it in load(d, "pool", skip_excluded=False))
            random.Random(sub_seed(a.seed, d)).shuffle(ids)
            self.order[d] = ids
        self.sel = {d: load(d, "selection") for d in a.domains}

        # providers and arms
        if a.reward == "corr":
            self.providers, self.prices = {}, {"none": 0.0}
            self.arms = [("none", d) for d in a.domains]
        else:
            self.providers = {k: Provider(k, a.domains) for k in a.providers}
            self.prices = {k: PRICES[k] for k in a.providers}
            self.arms = [(k, d) for k in a.providers for d in a.domains if self.providers[k].has(d)]
        kw = dict(seed=a.seed)
        if a.selector in ("headroom", "headroom_learned"):
            kw["ceilings"] = {(k, d): self.providers[k].selection_majority_accuracy(d) for k, d in self.arms}
            json.dump({f"{k}:{d}": m for (k, d), m in kw["ceilings"].items()},
                      open(f"{self.dir}/ceilings.json", "w"), indent=1)
        if a.selector == "efficiency":
            kw["g0"] = 0.002 * a.b / 8  # optimistic prior on gain per round, scaled with prompts per round
        if a.selector == "static":
            kw["provider"] = a.provider
        if a.selector == "fixed":
            k, d = a.arm.split(":")
            kw["arm"] = (k, d)
        self.selector = SELECTORS[a.selector](self.arms, self.prices, **kw)

        # student: vLLM for rollouts (created first, fixed KV size), HF + PEFT for updates
        self.tok = AutoTokenizer.from_pretrained(a.student)
        self.llm = LLM(a.student, enable_lora=True, max_lora_rank=a.lora_r, max_loras=2,
                       max_model_len=a.max_tokens + 1024, kv_cache_memory_bytes=int(a.kv_gib * 2**30),
                       seed=a.seed)
        model = AutoModelForCausalLM.from_pretrained(a.student, dtype=torch.bfloat16).cuda()
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if a.init_from:
            model = PeftModel.from_pretrained(model, f"{a.init_from}/adapter", is_trainable=True)
        else:
            model = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.0,
                                                     target_modules="all-linear", task_type="CAUSAL_LM"))
        model.enable_input_require_grads()
        self.model = model
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=a.lr, weight_decay=0.0)
        self.t, self.spent, self.lora_id = 0, 0.0, 0
        if a.init_from:
            st = json.load(open(f"{a.init_from}/state.json"))
            self.ptr.update(st["ptr"])
            opt_path = f"{a.init_from}/optimizer.pt"
            if os.path.exists(opt_path):
                self.opt.load_state_dict(torch.load(opt_path))
        self.pending_ckpts = sorted(a.checkpoints)
        self.lora = self.sync()

    # ------------------------------------------------------------------ helpers
    def emit(self, **rec):
        self.log.write(json.dumps(rec) + "\n")
        self.log.flush()

    def prompt_ids(self, messages):
        text = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        return self.tok(text, add_special_tokens=False).input_ids

    def sync(self):
        """Save the live adapter and return a fresh LoRARequest so vLLM samples from the current policy."""
        from vllm.lora.request import LoRARequest

        self.lora_id += 1
        path = f"{self.dir}/live/{self.lora_id % 2}"
        shutil.rmtree(path, ignore_errors=True)
        self.model.save_pretrained(path)
        return LoRARequest(f"live{self.lora_id}", self.lora_id, path)

    def generate(self, prompts, n, temperature, seed):
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        sp = SamplingParams(n=n, temperature=temperature, top_p=1.0, max_tokens=self.args.max_tokens,
                            seed=seed)
        return self.llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], sp,
                                 lora_request=self.lora, use_tqdm=False)

    def next_prompts(self, d, b):
        ids = []
        while len(ids) < b:
            i = self.order[d][self.ptr[d] % len(self.order[d])]
            self.ptr[d] += 1
            if i in self.items[d]:
                ids.append(i)
        return ids

    def progress(self):
        a = self.args
        return max(self.spent / a.budget if a.budget else 0.0, self.t / a.max_rounds)

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, n=None, tag="block"):
        acc, lens = {}, {}
        for d in self.args.domains:
            items = self.sel[d][:n] if n else self.sel[d]
            outs = self.generate([self.prompt_ids(it["messages"]) for it in items], 1, 0.0, 0)
            texts = [o.outputs[0].text for o in outs]
            scored = list(self.pool.map(evaluate_pair, list(zip(items, texts)), chunksize=4))
            acc[d] = sum(c for _, c in scored) / len(scored)
            lens[d] = sum(len(o.outputs[0].token_ids) for o in outs) / len(outs)
        self.emit(kind="eval", tag=tag, t=self.t, spent=round(self.spent, 3), n=n, acc=acc, mean_len=lens)
        return acc

    # ------------------------------------------------------------------ one round
    def round(self, arm):
        a, (k, d) = self.args, arm
        t0 = time.time()
        ids = self.next_prompts(d, a.b)
        items = [self.items[d][i] for i in ids]
        pids = [self.prompt_ids(it["messages"]) for it in items]
        outs = self.generate(pids, a.G, a.temperature, sub_seed(a.seed, "round", self.t))
        t_gen = time.time() - t0
        jobs = [(it, c.text) for it, o in zip(items, outs) for c in o.outputs]
        scored = list(self.pool.map(evaluate_pair, jobs, chunksize=2))
        t_score = time.time() - t0 - t_gen

        seqs, groups, kept, charge = [], [], 0, 0.0
        diag_rc, diag_rw = [], []
        for j, (i, p, o) in enumerate(zip(ids, pids, outs)):
            s = scored[j * a.G:(j + 1) * a.G]
            answers = [x for x, _ in s]
            correct = [c for _, c in s]
            if not a.no_prefilter and len(set(map(repr, answers))) == 1:
                continue  # constant reward under any agreement reward: skip before querying the provider
            kept += 1
            if a.reward == "corr":
                r = [float(c) for c in correct]
            else:
                charge += self.prices[k]
                r = REWARDS[a.reward](answers, self.providers[k].answers[i])
            for rr, c in zip(r, correct):
                (diag_rc if c else diag_rw).append(rr)
            r = np.array(r)
            adv = (r - r.mean()) / (r.std() + 1e-4) if r.std() > 0 else np.zeros_like(r)
            groups.append(dict(mean=float(r.mean()), informative=bool(r.std() > 0)))
            for c, A in zip(o.outputs, adv):
                if A != 0:
                    seqs.append((p, list(c.token_ids), float(A)))

        loss = self.step(seqs) if seqs else 0.0
        t_train = time.time() - t0 - t_gen - t_score
        self.lora = self.sync()
        self.t += 1
        self.spent += charge
        comp = [c for o in outs for c in o.outputs]
        self.emit(kind="round", t=self.t, arm=f"{k}:{d}", prompts=len(ids), kept=kept, charge=round(charge, 3),
                  spent=round(self.spent, 3), reward=float(np.mean([g["mean"] for g in groups])) if groups else None,
                  informative=float(np.mean([g["informative"] for g in groups])) if groups else 0.0,
                  seqs=len(seqs), loss=loss, mean_len=float(np.mean([len(c.token_ids) for c in comp])),
                  truncated=float(np.mean([c.finish_reason == "length" for c in comp])),
                  t_gen=round(t_gen, 1), t_score=round(t_score, 1), t_train=round(t_train, 1),
                  diag_acc=float(np.mean([c for _, c in scored])),
                  diag_q=float(np.mean(diag_rc)) if diag_rc else None,
                  diag_eps=float(np.mean(diag_rw)) if diag_rw else None)
        return charge

    def step(self, seqs):
        """One GRPO update, single iteration per batch (ratio = 1, no clipping, beta = 0): token-level
        policy gradient -sum(A * log pi) / total completion tokens (DAPO-style normalisation)."""
        a, model = self.args, self.model
        model.train()
        self.opt.zero_grad(set_to_none=True)
        total = sum(len(c) for _, c, _ in seqs)
        loss_sum = 0.0
        for m in range(0, len(seqs), a.micro_batch):
            mb = seqs[m:m + a.micro_batch]
            L = max(len(p) + len(c) for p, c, _ in mb)
            pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
            ids = torch.full((len(mb), L), pad, dtype=torch.long)
            att = torch.zeros((len(mb), L), dtype=torch.long)
            for i, (p, c, _) in enumerate(mb):
                ids[i, :len(p) + len(c)] = torch.tensor(p + c)
                att[i, :len(p) + len(c)] = 1
            logits = model(input_ids=ids.cuda(), attention_mask=att.cuda()).logits
            loss = 0.0
            for i, (p, c, A) in enumerate(mb):
                lg = logits[i, len(p) - 1:len(p) - 1 + len(c)].float()
                lp = torch.log_softmax(lg, -1).gather(-1, torch.tensor(c, device=lg.device)[:, None]).squeeze(-1)
                loss = loss - A * lp.sum()
            loss = loss / total
            loss.backward()
            loss_sum += float(loss)
            del logits
        torch.nn.utils.clip_grad_norm_(self.params, 1.0)
        self.opt.step()
        return loss_sum

    # ------------------------------------------------------------------ checkpoints
    def save(self, name):
        path = f"{self.dir}/{name}"
        self.model.save_pretrained(f"{path}/adapter")
        torch.save(self.opt.state_dict(), f"{path}/optimizer.pt")
        json.dump(dict(t=self.t, spent=self.spent, ptr=self.ptr, progress=self.progress(),
                       selector=self.selector.state()), open(f"{path}/state.json", "w"), indent=1)
        self.emit(kind="checkpoint", name=name, t=self.t, spent=round(self.spent, 3))

    # ------------------------------------------------------------------ main loop
    def train(self):
        a = self.args
        acc = self.evaluate(a.eval_n, tag="start")
        done = False
        while not done:
            affordable = [arm for arm in self.arms if self.spent + a.b * self.prices[arm[0]] <= a.budget + 1e-9]
            arm = self.selector.choose(affordable, acc)
            if arm is None or self.t >= a.max_rounds:
                break
            before, cost, n_rounds = acc, 0.0, 0
            for _ in range(a.block):
                if self.t >= a.max_rounds or self.spent + a.b * self.prices[arm[0]] > a.budget + 1e-9:
                    done = self.t >= a.max_rounds
                    break
                cost += self.round(arm)
                n_rounds += 1
                while self.pending_ckpts and self.progress() >= self.pending_ckpts[0] - 1e-9:
                    f = self.pending_ckpts.pop(0)
                    self.save(f"ckpt_{round(100 * f):03d}")
            acc = self.evaluate(a.eval_n)
            self.selector.update(arm, before, acc, cost, rounds=n_rounds)
            self.emit(kind="block", t=self.t, arm=f"{arm[0]}:{arm[1]}", cost=round(cost, 3), acc_before=before,
                      acc_after=acc, selector=self.selector.state())
        self.save("final")
        final = self.evaluate(a.final_eval_n, tag="final")
        json.dump(dict(rounds=self.t, spent=self.spent, final_acc=final,
                       final_mean=sum(final.values()) / len(final)), open(f"{self.dir}/summary.json", "w"), indent=1)
        shutil.rmtree(f"{self.dir}/live", ignore_errors=True)
        self.pool.shutdown()


def main():
    Run(parse()).train()


if __name__ == "__main__":
    main()
