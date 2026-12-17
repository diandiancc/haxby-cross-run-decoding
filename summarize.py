"""Summarize only complete predictions. Rows of confusion matrices are true labels."""
import csv
from collections import Counter
import numpy as np
from experiment import save,base,files
out=base/'results'
allrows=[]
for s in range(1,7):
    with (out/f'sub{s}.csv').open() as f: allrows.extend(csv.DictReader(f))
methods=sorted(set(r['method'] for r in allrows))
labels=sorted(set(r['actual'] for r in allrows))
assert len(methods)==len(labels)==8
expected={(p.name,k) for p in files if p.name.endswith('.gz') for k in labels}
assert len(expected)==568
stats={}
for m in methods:
    subrows=[r for r in allrows if r['method']==m]
    assert len(subrows)==568 and {(r['run'],r['actual']) for r in subrows}==expected
    assert all(r['run'].startswith('sub-'+r['subject']+'_') for r in subrows)
    stats[m]=np.array([np.mean([r['actual']==r['predicted'] for r in subrows if r['subject']==str(s)]) for s in range(1,7)])
    counts=Counter((r['actual'],r['predicted']) for r in subrows)
    save(out,'confusion_'+m,'actual '+' '.join(labels),[[x]+[counts[x,y] for y in labels] for x in labels])
rows=[[m,*v,v.mean(),v.std(ddof=1)] for m,v in stats.items()]
save(out,'summary','method S1 S2 S3 S4 S5 S6 mean sd',rows)
for m,v in stats.items():print(m,np.round(100*v,2),round(100*v.mean(),3),round(100*v.std(ddof=1),3))
a=np.stack([np.loadtxt(out/f'null{s}.txt') for s in range(1,7)])
assert a.shape==(6,1999) and np.allclose(a[:,0],stats['ridge_5s'])
v=a.mean(0)
rows=[]
for name,part in [('within',v[1:1000]),('schedule',v[1000:])]:
    rows.append([name,v[0],part.mean(),*np.percentile(part,[2.5,97.5]),(1+np.sum(part>=v[0]-1e-10))/1000])
    print(rows[-1])
save(out,'permutations','scheme observed null_mean null_p025 null_p975 p',rows)
controls=np.stack([np.loadtxt(out/f'control{s}.txt') for s in range(1,7)])
assert controls.shape==(6,100,2)
rows=[]
for j,m in enumerate(['top100_5s','top500_5s']):
    assert np.allclose(controls[:,0,j],stats[m])
    v=controls[:,:,j].mean(0)
    part=v[1:]
    rows.append([m,v[0],part.mean(),*np.percentile(part,[2.5,97.5]),(1+np.sum(part>=v[0]-1e-10))/100])
    print(rows[-1])
save(out,'schedule_centroid','method observed null_mean null_p025 null_p975 p',rows)
