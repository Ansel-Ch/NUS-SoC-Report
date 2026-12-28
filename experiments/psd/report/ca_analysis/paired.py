import json,glob,re,statistics as st,math
exec(open('branches.py').read().split("print('n branches'")[0])
T=4.303
for c in C:
    for d in D:
        vs={p:[rows[(c,p,d,s)]['v'] for s in range(3)] for p in P}
        best=max(P,key=lambda p:st.mean(vs[p]))
        clear=[]
        for p in P:
            if p==best: continue
            diff=[vs[best][s]-vs[p][s] for s in range(3)]
            m=st.mean(diff); se=st.stdev(diff)/math.sqrt(3)
            if m-T*se>0: clear.append(f'{p}({m:+.3f},lo {m-T*se:+.3f})')
            # also count seeds where best wins
        wins={p:sum(vs[best][s]>vs[p][s] for s in range(3)) for p in P if p!=best}
        print(f'{c} {d:10s} best={best:13s} paired-clears: {clear}  seed-wins:{wins}')
# per-seed best provider per domain at each checkpoint
print()
for d in D:
    for c in C:
        print(d,c,[max(P,key=lambda p:rows[(c,p,d,s)]['v']) for s in range(3)])
