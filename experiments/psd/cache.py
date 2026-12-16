"""Provider response cache: m responses per prompt, generated once and charged later as if live.

Writes $FYP/cache/<tag>/<domain>.<split>.jsonl, one record per prompt: {id, texts, lens, truncated}.
score_cache.py then adds canonical `answers` to every record, and `correct` only on labelled splits
(selection), so pool records never carry ground truth. Resumable: finished (domain, split) files are
skipped.
Usage: python cache.py --model microsoft/phi-4 --tag phi4
"""

import argparse
import json
import os
import subprocess
import sys
import time

from vllm import LLM, SamplingParams

from tasks import load

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--domains", nargs="+", default=["countdown3", "math", "kodcode"])
ap.add_argument("--splits", nargs="+", default=["selection", "pool"])
ap.add_argument("--m", type=int, default=4)
ap.add_argument("--temperature", type=float, default=0.7)
ap.add_argument("--max_tokens", type=int, default=2048)
ap.add_argument("--limit", type=int, default=None, help="first N prompts per split (smoke tests)")
args = ap.parse_args()

out = os.path.join(os.environ["FYP"], "cache", args.tag)
os.makedirs(out, exist_ok=True)
meta_path = f"{out}/meta.json"
meta = json.load(open(meta_path)) if os.path.exists(meta_path) else dict(
    model=args.model, m=args.m, temperature=args.temperature, top_p=0.95, max_tokens=args.max_tokens, chunks={})

todo = []
for d in args.domains:
    for split in args.splits:
        items = load(d, split, args.limit)
        path = f"{out}/{d}.{split}.jsonl"
        if os.path.exists(path) and sum(1 for _ in open(path)) == len(items):
            print(f"skip {d}.{split}")
            continue
        todo.append((d, split, items, path))

if todo:
    llm = LLM(args.model, dtype="auto", max_model_len=args.max_tokens + 1024, gpu_memory_utilization=0.9, seed=0)
    sp = SamplingParams(n=args.m, temperature=args.temperature, top_p=0.95, max_tokens=args.max_tokens, seed=0)
    for d, split, items, path in todo:
        t0 = time.time()
        outs = llm.chat([it["messages"] for it in items], sp, use_tqdm=False)
        dt = time.time() - t0
        toks = sum(len(c.token_ids) for o in outs for c in o.outputs)
        with open(path + ".tmp", "w") as f:
            for it, o in zip(items, outs):
                f.write(json.dumps(dict(id=it["id"], texts=[c.text for c in o.outputs],
                                        lens=[len(c.token_ids) for c in o.outputs],
                                        truncated=[c.finish_reason == "length" for c in o.outputs])) + "\n")
        os.replace(path + ".tmp", path)
        meta["chunks"][f"{d}.{split}"] = dict(prompts=len(items), gen_s=round(dt), gen_tokens=toks,
                                              tok_per_s=round(toks / dt), mean_len=round(toks / len(items) / args.m))
        json.dump(meta, open(meta_path, "w"), indent=1)
        print(f"{d}.{split}: {len(items)} prompts, {toks} tokens in {dt:.0f}s ({toks / dt:.0f} tok/s)", flush=True)
    del llm

sys.exit(subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "score_cache.py"), args.tag]).returncode)
