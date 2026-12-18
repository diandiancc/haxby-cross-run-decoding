"""Independent checks on grouped output tables, no subject labels uploaded."""
from report import *
from collections import Counter
idrows=load(out/'identity.csv')
assert len(idrows)==71 and len(set(r['run'] for r in idrows))==71
assert all(float(r['max_error'])<1e-10 and all(float(r[f'top{k}'])==1 for k in K) for r in idrows)
split=load(out/'split.csv')
assert len(split)==6*20*7*3 and all(not set(r['left'].split(','))&set(r['right'].split(',')) for r in split)
P=load(out/'predictions.csv')
assert Counter((r['method'],r['k'],r['model']) for r in P)==Counter({(m,str(k),c):568 for m in methods for k in K for c in models})
for row in load(out/'tests.csv'):
    def values(m):
        T=[r for r in P if r['method']==m and r['model']=='both' and r['k']=='500']
        return np.array([np.mean([r['actual']==r['predicted'] for r in T if r['subject']==str(s)]) for s in range(1,7)])
    d=values(row['left'])-values(row['right'])
    p=np.mean([abs(np.dot(d,z))+1e-10>=abs(d.sum()) for z in itertools.product([1,-1],repeat=6)])
    assert np.isclose(float(row['p']),p) and np.isclose(float(row['delta']),d.mean())
print('Verified 213 normalized selections, 120 disjoint splits, 35784 predictions and three paired tests.')
