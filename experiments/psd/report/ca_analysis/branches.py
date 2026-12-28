import json, glob, re, itertools, statistics as st, math, sys
R='/home/ansel/fyp/runs'
P=['phi4','qwen7b','coder7b','qwen3b','phi4mini','phi4_degraded']; D=['countdown3','math','kodcode']; C=['c00','c25','c50','c75']
def ck(s,c):
    f=f'{R}/base_student/summary.json' if c=='c00' else f'{R}/ckpteval_s{s}_{c}/summary.json'
    return json.load(open(f))['acc']
rows={}
for f in glob.glob(f'{R}/br_s*_c*_*/summary.json'):
    s,c,p,d=re.match(r'.*/br_s(\d)_(c\d\d)_(.+)_(countdown3|math|kodcode)/summary.json',f).groups()
    S=json.load(open(f)); b=ck(int(s),c); a=S['final_acc']
    dU=sum(a.values())/3-sum(b.values())/3
    rows[(c,p,d,int(s))]=dict(dU=dU, dd=a[d]-b[d], spent=S['spent'], v=1000*dU/S['spent'], vd=1000*(a[d]-b[d])/S['spent'])
print('n branches',len(rows))
T=4.303 # t_{0.975,2}
def agg(c,p,d,key):
    xs=[rows[(c,p,d,s)][key] for s in range(3)]
    m=st.mean(xs); se=st.stdev(xs)/math.sqrt(3)
    return m, m-T*se, m+T*se, xs
out={}
for key,lab in [('v','v_hat utility per 1000 units'),('dU','raw utility gain'),('dd','in-domain gain')]:
    print(f'\n=== {lab} (mean over 3 seeds, 95% t-interval) ===')
    for c in C:
        print(f'-- {c}')
        for d in D:
            res={p:agg(c,p,d,key) for p in P}
            best=max(res,key=lambda p:res[p][0])
            rk=sorted(P,key=lambda p:-res[p][0])
            sep=[p for p in P if p!=best and res[best][1]>res[p][2]]
            print(f'  {d:10s} best={best:14s} ' + ' '.join(f'{p}:{res[p][0]:+.3f}[{res[p][1]:+.3f},{res[p][2]:+.3f}]' for p in rk))
            print(f'  {"":10s} best interval clears: {sep}')
            out.setdefault(key,{}).setdefault(c,{})[d]={p:res[p][:3] for p in P}
json.dump({k:{c:{d:{p:list(v) for p,v in dd.items()} for d,dd in cc.items()} for c,cc in kk.items()} for k,kk in out.items()},open(sys.argv[1],'w'),indent=1)
# Kendall tau between consecutive checkpoints per domain, on v
def tau(a,b):
    n=0;s=0
    for i,j in itertools.combinations(range(len(a)),2):
        x=(a[i]-a[j])*(b[i]-b[j]); s+= (x>0)-(x<0); n+=1
    return s/n
print('\nKendall tau of provider ranking by v_hat between consecutive checkpoints')
for d in D:
    print(' ',d,[round(tau([out['v'][C[i]][d][p][0] for p in P],[out['v'][C[i+1]][d][p][0] for p in P]),2) for i in range(3)])
# spend per branch by provider
print('\nmean spend per 20-round branch:',{p:round(st.mean(r['spent'] for k,r in rows.items() if k[1]==p)) for p in P})
