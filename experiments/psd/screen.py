"""Provider screen: sample n completions per prompt on the first `per_domain` selection items of
each domain, save them, then score them with rescore.py in a separate process (scoring uses
signal-based timeouts and a process pool, which must not share a process with the vLLM engine).

Writes $FYP/screen/<tag>.jsonl (one record per prompt) and <tag>.json (summary).
Usage: python screen.py --model microsoft/phi-4 --tag phi4
       python screen.py --model Qwen/Qwen2.5-1.5B-Instruct --tag student --n 8 --temperature 1.0 --max_tokens 512
       python screen.py --model X --tag x@hard --domains math kodcode countdown --max_tokens 2048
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
ap.add_argument("--domains", nargs="+", default=["countdown", "gsm8k", "code"])
ap.add_argument("--per_domain", type=int, default=200)
ap.add_argument("--n", type=int, default=4)
ap.add_argument("--temperature", type=float, default=0.7)
ap.add_argument("--max_tokens", type=int, default=1024)
ap.add_argument("--gpu_mem", type=float, default=0.9)
args = ap.parse_args()

out_dir = os.path.join(os.environ["FYP"], "screen")
os.makedirs(out_dir, exist_ok=True)
items = [it for d in args.domains for it in load(d, "selection", args.per_domain)]

t0 = time.time()
llm = LLM(args.model, dtype="auto", max_model_len=args.max_tokens + 1024,
          gpu_memory_utilization=args.gpu_mem, seed=0)
load_s = time.time() - t0
sp = SamplingParams(n=args.n, temperature=args.temperature, top_p=0.95 if args.temperature < 1 else 1.0,
                    max_tokens=args.max_tokens, seed=0)
t0 = time.time()
outs = llm.chat([it["messages"] for it in items], sp, use_tqdm=False)
gen_s = time.time() - t0
gen_tokens = sum(len(c.token_ids) for o in outs for c in o.outputs)

with open(f"{out_dir}/{args.tag}.jsonl", "w") as f:
    for it, o in zip(items, outs):
        f.write(json.dumps(dict(id=it["id"], domain=it["domain"], texts=[c.text for c in o.outputs],
                                lens=[len(c.token_ids) for c in o.outputs],
                                truncated=[c.finish_reason == "length" for c in o.outputs])) + "\n")
summary = dict(model=args.model, tag=args.tag, n=args.n, temperature=args.temperature,
               max_tokens=args.max_tokens, load_s=round(load_s), gen_s=round(gen_s),
               gen_tok_per_s=round(gen_tokens / gen_s), domains={})
for d in args.domains:
    rs = [(o, it) for it, o in zip(items, outs) if it["domain"] == d]
    lens = [len(c.token_ids) for o, _ in rs for c in o.outputs]
    summary["domains"][d] = dict(prompts=len(rs), mean_len=round(sum(lens) / len(lens)),
                                 truncated=round(sum(c.finish_reason == "length" for o, _ in rs for c in o.outputs)
                                                 / len(lens), 3))
json.dump(summary, open(f"{out_dir}/{args.tag}.json", "w"), indent=1)
print(f"generated {gen_tokens} tokens in {gen_s:.0f}s; scoring", flush=True)
del llm
sys.exit(subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "rescore.py"), args.tag]).returncode)
