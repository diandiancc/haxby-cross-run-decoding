from stability import *
def load(p):
    with p.open() as f:return list(csv.DictReader(f))
def main():
    P=load(out/'predictions.csv')
    assert len(P)==63*568 and len(set((r['run'],r['method'],r['model'],r['k'],r['actual']) for r in P))==len(P)
    prior=base/'adaptive'/'predictions.csv'
    if prior.exists():
        m={'euclid':'raw','both':'both','ridge':'ridge'}
        old={(r['run'],r['actual'],r['model'],r['k']):r['predicted'] for r in load(prior)}
        z=[old[r['run'],r['actual'],m[r['model']],r['k']]==r['predicted'] for r in P if r['method']=='D']
        print('Baseline matched',sum(z),len(z));assert all(z)
    data=load(out/'diagnostics.csv')
    split=load(out/'split.csv')
    A=load(out/'accuracy.csv')
    result=[]
    for k in K:
        for method in methods:
            def sub(rows):return [r for r in rows if r['k']==str(k) and r['method']==method]
            def summary(rows,key):
                return np.mean([np.mean([float(r[key]) for r in rows if r['subject']==str(s)]) for s in range(1,7)])
            row=[]
            for model in models:
                a=next(r for r in sub(A) if r['model']==model)
                v=[r for r in sub(P) if r['model']==model]
                assert len(v)==568
                for i in range(1,7):
                    assert np.isclose(float(a['S'+str(i)]),np.mean([r['actual']==r['predicted'] for r in v if r['subject']==str(i)]))
                row.append(float(a['mean']))
            row+=[summary(sub(data),c) for c in ['overlap_D','heldout_r','pair_cv']]
            row+=[summary(sub(split),c) for c in ['overlap','jaccard']]
            result.append([method,k,*row])
            print(method,k,np.round(row,4))
    save('summary','method k euclid both ridge overlap_D heldout_r pair_cv split_overlap split_jaccard',result)
if __name__=='__main__':main()
