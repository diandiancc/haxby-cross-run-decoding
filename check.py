"""Recompute the paper's comparisons directly from held-out predictions."""
from pathlib import Path
from collections import defaultdict
import csv, itertools
import numpy as np
root=Path(__file__).resolve().parent
def read(p):
    with (root/p).open() as f: return list(csv.DictReader(f))
def main():
    rows=read('adaptive/predictions.csv')
    truth={(r['run'],r['actual']) for r in rows}
    assert len(truth)==568 and len(rows)==22720
    pred={}
    hits=defaultdict(list)
    for r in rows:
        subject=int(r['subject'])
        key=(r['model'],r['k'],r['run'],r['actual'])
        assert key not in pred and r['run'].startswith(f'sub-{subject}_')
        pred[key]=r['predicted']
        hits[key[:2]+(subject,)].append(int(r['predicted']==r['actual']))
    scores={}
    for r in read('adaptive/accuracy.csv'):
        key=r['model'],r['k']
        assert [len(hits[key+(s,)]) for s in range(1,7)]==[96,96,96,96,88,96]
        v=np.array([np.mean(hits[key+(s,)]) for s in range(1,7)])
        assert np.allclose(v,[float(r['S'+str(s)]) for s in range(1,7)])
        assert np.isclose(v.mean(),float(r['mean'])) and np.isclose(v.std(ddof=1),float(r['sd']))
        scores['_'.join(key)]=v
    assert len(scores)==40
    selection=read('adaptive/selection.csv')
    assert len(selection)==355
    for r in selection:
        k=max(['25','50','100','200','500','1000','2000'],key=lambda k:int(r['correct_'+k]))
        assert k==r['selected']
        for run,cls in truth:
            if run==r['run']:
                assert pred[r['model'],k,run,cls]==pred[r['model'],'adaptive',run,cls]
    rows=read('adaptive/paired.csv')
    signs=np.array(list(itertools.product([-1,1],repeat=6)))
    prev=0
    for i,r in enumerate(sorted(rows,key=lambda r:float(r['p']))):
        d=scores[r['model']]-scores[r['baseline']]
        p=np.mean(abs(signs@d)>=abs(sum(d))-1e-10)
        prev=max(prev,min(1,p*(3-i)))
        assert np.allclose([p,prev,d.mean()],[float(r[c]) for c in ('p','holm','delta')])
    for model in ['raw','cov','both','ridge']:
        delta=100*(scores[model+'_2000']-scores[model+'_100'])
        print(model,'2000 minus 100 (pp)',delta.round(2),'mean',delta.mean().round(3))
    for model in ['both','ridge']:
        print(model,'correct',sum(sum(hits[model,'adaptive',s]) for s in range(1,7)))
    for name in ['accuracy','paired','audit']:
        for ref,new in zip(read('expected/'+name+'.csv'),read('adaptive/'+name+'.csv')):
            for k,v in ref.items():
                if v!=new[k]:assert np.isclose(float(v),float(new[k]))
        assert len(read('expected/'+name+'.csv'))==len(read('adaptive/'+name+'.csv'))
    print('Passed: 40 settings, 22,720 predictions, 355 inner selections, 3 paired tests.')
if __name__=='__main__':main()
