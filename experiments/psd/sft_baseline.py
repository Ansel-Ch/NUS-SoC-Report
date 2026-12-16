"""Off-policy baseline: SFT on provider responses bought with the same budget B.

Allocation `uniform` splits B equally over all (provider, domain) arms; `provider:<k>` splits it over
provider k's domains. Each bought pool prompt costs c_k and yields m cached responses; we keep the one
carrying the provider's own modal answer (label-free self-consistency; no ground truth), or skip the
prompt if the provider gave no valid answer (it is still charged). Then LoRA SFT, completion-only loss.
Usage: python sft_baseline.py --run sft_uniform_s0 --allocation uniform
       python sft_baseline.py --run sft_qwen7b_s0 --allocation provider:qwen7b
Evaluate afterwards with evaluate_adapter.py on $FYP/runs/<run>/final/adapter.
"""

import argparse
import json
import os
import random
from collections import Counter

from providers import DOMAINS, POOL, PRICES, Provider
from tasks import load

FYP = os.environ["FYP"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--student", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--allocation", default="uniform")
    ap.add_argument("--providers", nargs="+", default=list(POOL))
    ap.add_argument("--domains", nargs="+", default=list(DOMAINS))
    ap.add_argument("--budget", type=float, default=2400)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = f"{FYP}/runs/{args.run}"
    os.makedirs(out, exist_ok=False)
    json.dump(vars(args), open(f"{out}/config.json", "w"), indent=1)

    if args.allocation == "uniform":
        arms = [(k, d) for k in args.providers for d in args.domains]
    else:
        k = args.allocation.split(":", 1)[1]
        arms = [(k, d) for d in args.domains]
    provs = {k: Provider(k, args.domains) for k in {k for k, _ in arms}}
    pools = {d: {it["id"]: it for it in load(d, "pool")} for d in args.domains}

    rows, spent, bought = [], 0.0, Counter()
    for k, d in arms:
        ids = sorted(pools[d])
        random.Random(f"{args.seed}:{d}").shuffle(ids)  # seeded prompt order per domain
        n = min(int(args.budget / len(arms) / PRICES[k]), len(ids))
        for i in ids[:n]:
            spent += PRICES[k]
            bought[f"{k}:{d}"] += 1
            ans = provs[k].answers[i]
            valid = [a for a in ans if a is not None]
            if not valid:
                continue
            mode = Counter(valid).most_common(1)[0][0]
            text = provs[k].texts[i][ans.index(mode)]
            rows.append(dict(prompt=pools[d][i]["messages"], completion=[{"role": "assistant", "content": text}]))
    random.Random(args.seed).shuffle(rows)
    json.dump(dict(spent=spent, bought=bought, examples=len(rows)), open(f"{out}/data.json", "w"), indent=1)
    print(f"bought {sum(bought.values())} prompts for {spent:.1f}; {len(rows)} SFT examples")

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    tok = AutoTokenizer.from_pretrained(args.student)
    cfg = SFTConfig(output_dir=f"{out}/trainer", learning_rate=args.lr, lr_scheduler_type="cosine",
                    warmup_steps=0.03, num_train_epochs=args.epochs, per_device_train_batch_size=8,
                    gradient_accumulation_steps=2, max_length=3072, bf16=True, gradient_checkpointing=True,
                    logging_steps=10, save_strategy="no", report_to="none", seed=args.seed)
    peft = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0, target_modules="all-linear",
                      task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=args.student, args=cfg, train_dataset=Dataset.from_list(rows),
                         processing_class=tok, peft_config=peft)
    trainer.train()
    trainer.model.save_pretrained(f"{out}/final/adapter")
    json.dump(trainer.state.log_history, open(f"{out}/train_log.json", "w"))
    del trainer
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
