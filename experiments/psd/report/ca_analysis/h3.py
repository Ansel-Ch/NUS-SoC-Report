"""H3: test utility per condition, mean over 3 seeds with 95% bootstrap over seeds and test
items, and paired differences against the best single provider. Writes a LaTeX table."""
import json, sys, random, statistics as st, collections
R = '/home/ansel/fyp/runs'
D = ['countdown3', 'math', 'kodcode']
COND = [  # (tag, label, group)
    ('static_qwen3b', 'Qwen2.5-3B only', 'static'),
    ('static_phi4mini', 'Phi-4-mini only', 'static'),
    ('static_qwen7b', 'Qwen2.5-7B only', 'static'),
    ('static_coder7b', 'Qwen-Coder-7B only', 'static'),
    ('static_phi4', 'Phi-4 only', 'static'),
    ('uniform', 'Uniform', 'ref'),
    ('headroomL', 'Headroom, learned eff.', 'adaptive'),
    ('dtscost', 'Cost-aware Thompson', 'adaptive'),
    ('ctrl', 'Correctness, no provider', 'control'),
    ('sft', 'SFT on responses', 'control'),
]

def items(path):
    out = collections.defaultdict(list)
    for l in open(path):
        r = json.loads(l); out[r['id'].split('/')[0]].append((int(r['id'].split('/')[-1]), bool(r['correct'])))
    return {d: [c for _, c in sorted(v)] for d, v in out.items()}

base = items(f'{R}/base_student/test.jsonl')
data, meta = {}, {}
for tag, _, _ in COND:
    data[tag] = [items(f'{R}/test_main_{tag}_s{s}/summary.jsonl') for s in range(3)]
    ms = []
    for s in range(3):
        m = json.load(open(f'{R}/main_{tag}_s{s}/summary.json'))
        if tag == 'sft': m = dict(spent=json.load(open(f'{R}/main_sft_s{s}/data.json'))['spent'])
        ms.append(m)
    meta[tag] = ms
N = {d: len(base[d]) for d in D}
assert all(len(data[t][s][d]) == N[d] for t in data for s in range(3) for d in D)

def util(rows, idx):  # mean of per-domain accuracy over resampled items
    return sum(sum(rows[d][i] for i in idx[d]) / len(idx[d]) for d in D) / 3

full = {d: list(range(N[d])) for d in D}
point = {t: st.mean(util(data[t][s], full) for s in range(3)) for t in data}
point_seed = {t: [util(data[t][s], full) for s in range(3)] for t in data}
dom = {t: {d: st.mean(sum(data[t][s][d]) / N[d] for s in range(3)) for d in D} for t in data}
best_static = max((t for t, _, g in COND if g == 'static'), key=lambda t: point[t])

random.seed(0); B = 2000
boot = collections.defaultdict(list); diff = collections.defaultdict(list)
for _ in range(B):
    seeds = [random.randrange(3) for _ in range(3)]
    idx = {d: [random.randrange(N[d]) for _ in range(N[d])] for d in D}
    u = {t: st.mean(util(data[t][s], idx) for s in seeds) for t in data}
    for t in data:
        boot[t].append(u[t]); diff[t].append(u[t] - u[best_static])
ci = lambda xs: (sorted(xs)[int(0.025 * len(xs))], sorted(xs)[int(0.975 * len(xs)) - 1])

res = {}
for tag, label, g in COND:
    rounds = [m.get('rounds') for m in meta[tag]]; spent = [m.get('spent') for m in meta[tag]]
    res[tag] = dict(label=label, group=g, mean=point[tag], ci=ci(boot[tag]), seeds=point_seed[tag], dom=dom[tag],
                    diff=point[tag] - point[best_static], diff_ci=ci(diff[tag]),
                    rounds=st.mean(r for r in rounds if r) if any(rounds) else None,
                    spent=st.mean(s for s in spent if s) if any(spent) else None)
res['_base'] = dict(dom={d: sum(base[d]) / N[d] for d in D}, mean=util(base, full))
res['_best_static'] = best_static
json.dump(res, open(sys.argv[1], 'w'), indent=1)

f = lambda x: f'{x:.3f}'
L = [r'\begin{table}[htbp]', r'\centering', r'\footnotesize', r'\setlength{\tabcolsep}{2.5pt}',
     r'\begin{tabular}{@{}lrccccc@{}}', r'\toprule',
     r' & & \multicolumn{3}{c}{\textbf{Test accuracy}} & & \\', r'\cmidrule(l){3-5}',
     r'\textbf{Condition} & \textbf{Rounds} & \textbf{Countdown} & \textbf{MATH} & \textbf{Code} & '
     r'\textbf{Utility [95\% CI]} & \textbf{Diff. [95\% CI]} \\', r'\midrule',
     rf'Untrained student & -- & {f(res["_base"]["dom"]["countdown3"])} & {f(res["_base"]["dom"]["math"])} & '
     rf'{f(res["_base"]["dom"]["kodcode"])} & {f(res["_base"]["mean"])} & \\', r'\midrule']
prev = 'static'
for tag, label, g in COND:
    r = res[tag]
    if g != prev and g in ('ref', 'adaptive', 'control') and not (prev == 'ref' and g == 'adaptive'):
        L.append(r'\midrule')
    prev = g
    rounds = f'{r["rounds"]:.0f}' if r['rounds'] else '--'
    spent = '--' if tag == 'ctrl' or not r['spent'] else f'{r["spent"]:,.0f}'
    vs = '--' if tag == best_static else f'{r["diff"]:+.3f} [{r["diff_ci"][0]:+.3f}, {r["diff_ci"][1]:+.3f}]'
    L.append(f'{label} & {rounds} & {f(r["dom"]["countdown3"])} & {f(r["dom"]["math"])} & '
             f'{f(r["dom"]["kodcode"])} & {f(r["mean"])} [{f(r["ci"][0])}, {f(r["ci"][1])}] & {vs} \\\\')
L += [r'\bottomrule', r'\end{tabular}',
      r'\caption{Test results of the main runs at budget $B = 2{,}400$, means over three seeds. Utility is the mean '
      r'of the three domain accuracies. Intervals are 95\% bootstrap intervals over seeds and test items; the last '
      rf'column is the paired difference from the best single provider, {res[best_static]["label"].replace(" only", "")}. '
      r'Rounds are gradient steps, capped at 400; SFT takes no rounds. Runs that reached the cap stopped before spending the whole budget; mean spend was lowest for Qwen2.5-3B alone (1,374 units).}',
      r'\label{ca:tab:h3}', r'\end{table}']
import re as _re
open(sys.argv[2], 'w').write(_re.sub(r'(?<![\w{])-(?=\d)', '$-$', '\n'.join(L)) + '\n')
for tag, *_ in COND:
    r = res[tag]
    print(f'{tag:16s} {r["mean"]:.3f} [{r["ci"][0]:.3f},{r["ci"][1]:.3f}] seeds {[round(x,3) for x in r["seeds"]]} '
          f'diff {r["diff"]:+.3f} [{r["diff_ci"][0]:+.3f},{r["diff_ci"][1]:+.3f}] dom {[round(v,3) for v in r["dom"].values()]}')
print('base', res['_base'], 'best static', best_static)
