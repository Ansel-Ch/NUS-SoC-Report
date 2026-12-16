"""Greedy evaluation of the student (optionally with a LoRA adapter) on a labelled split.
Writes <out>.json with per-domain accuracy and <out>.jsonl with per-item records.
Usage: python evaluate_adapter.py --adapter $FYP/runs/hr_s0/final/adapter --split test --out $FYP/runs/hr_s0/test
       python evaluate_adapter.py --split test --out $FYP/runs/base/test        # base student
"""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

from providers import DOMAINS
from tasks import evaluate_pair, load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--split", default="test", choices=["selection", "monitor", "test"])
    ap.add_argument("--domains", nargs="+", default=list(DOMAINS))
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(args.student, enable_lora=bool(args.adapter), max_lora_rank=args.lora_r,
              max_model_len=args.max_tokens + 1024, gpu_memory_utilization=0.85, seed=0)
    lora = LoRARequest("eval", 1, args.adapter) if args.adapter else None
    sp = SamplingParams(n=1, temperature=0.0, max_tokens=args.max_tokens)
    acc, recs = {}, []
    with ProcessPoolExecutor(32, mp_context=mp.get_context("spawn")) as ex:
        for d in args.domains:
            items = load(d, args.split, args.n)
            outs = llm.chat([it["messages"] for it in items], sp, lora_request=lora, use_tqdm=False)
            texts = [o.outputs[0].text for o in outs]
            scored = list(ex.map(evaluate_pair, list(zip(items, texts)), chunksize=4))
            acc[d] = sum(c for _, c in scored) / len(scored)
            recs += [dict(id=it["id"], correct=bool(c), text=t) for it, t, (_, c) in zip(items, texts, scored)]
    res = dict(adapter=args.adapter, split=args.split, acc=acc, mean=sum(acc.values()) / len(acc),
               n={d: len(load(d, args.split, args.n)) for d in args.domains})
    json.dump(res, open(f"{args.out}.json", "w"), indent=1)
    with open(f"{args.out}.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
