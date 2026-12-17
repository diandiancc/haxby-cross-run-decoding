"""Nested leave-one-run-out comparisons for ds000105. Run python3 adaptive.py."""
import argparse, csv, itertools
from pathlib import Path
import numpy as np
from decode import base,files,blocks
from experiment import save
D=base/'adaptive'
D.mkdir(exist_ok=True)
KS=[25,50,100,200,500,1000,2000]
MODELS=['raw','center','cov','both','ridge']
Y=np.arange(8)
def classify(train,test):
    # Shape of each returned prediction is (model, feature count, test runs, classes).
    centers=train.mean(0)
    f=centers.var(0)/(train.var(0).mean(0)+1e-6)
    ix=np.argsort(-f,kind='stable')[:max(KS)]
    assert f[ix[-1]]>0
    tr=train[:,:,ix].astype(float)
    te=test[:,:,ix].astype(float)
    ans=np.empty((len(MODELS),len(KS),len(test),8),dtype=int)
    for centered in [0,1]:
        if centered:
            tr=tr-tr.mean(axis=1,keepdims=True)
            te=te-te.mean(axis=1,keepdims=True)
        for j,k in enumerate(KS):
            z=tr[:,:,:k]
            q=te[:,:,:k].reshape(-1,k)
            c=z.mean(axis=0)
            def nearest(w):
                return (2*q@w.T-(c*w).sum(1)).argmax(1).reshape(-1,8)
            ans[centered,j]=nearest(c)
            # Woodbury identity for a 50/50 shrinkage covariance; omit common scale.
            R=(z-c).reshape(-1,k)
            A=R@R.T
            A.flat[::len(A)+1]+=np.trace(A)/k
            w=c-np.linalg.solve(A,R@c.T).T@R
            ans[2+centered,j]=nearest(w)
            if not centered:
                X=z.reshape(-1,k)
                mu=X.mean(0)
                X=X-mu
                G=X@X.T
                G.flat[::len(G)+1]+=0.1*np.trace(G)/len(G)
                weights=np.linalg.solve(G,np.tile(np.eye(8),(len(z),1)))
                ans[4,j]=((q-mu)@X.T@weights).argmax(1).reshape(-1,8)
    return ans

def nested(x):
    n=len(x)
    val=np.zeros((n,len(MODELS),len(KS)),int)
    folds=np.arange(n)
    # Omitting i and j gives the same training set in either order. Test rows
    # are processed independently. Only predictions on j select k for outer i.
    for i,j in itertools.combinations(folds,2):
        p=classify(x[(folds!=i)&(folds!=j)],x[[i,j]])
        val[i]+=(p[:,:,1]==Y).sum(-1)
        val[j]+=(p[:,:,0]==Y).sum(-1)
    chosen=val.argmax(2)
    preds=np.stack([classify(x[folds!=i],x[[i]])[:,:,0] for i in folds])
    tuned=preds[folds[:,None],np.arange(len(MODELS)),chosen]
    return np.concatenate((preds,tuned[:,:,None,:]),axis=2),val,chosen

def test(a,b):
    d=a-b
    flips=np.array(list(itertools.product([-1,1],repeat=len(d))))
    p=np.mean(np.abs(flips@d)>=abs(d.sum())-1e-10)
    return [*d,d.mean(),p]

def main(cache=None):
    scores=[]; records=[]; logs=[]
    for s in range(1,7):
        paths=[p for p in files if p.name.startswith(f'sub-{s}_') and p.name.endswith('.gz')]
        assert len(paths)==(11 if s==5 else 12)
        if cache:
            x=np.load(Path(cache)/f'{s}.npy')
            labels=blocks(paths[0])[1]
        else:
            pairs=[blocks(p) for p in paths]
            labels=pairs[0][1]
            assert all(l==labels for _,l in pairs)
            x=np.stack([v[:,1,:] for v,_ in pairs])
            del pairs
        assert len(x)==len(paths)
        pred,val,chosen=nested(x)
        scores.append((pred==Y).mean((0,3)))
        with (base/'results'/f'sub{s}.csv').open() as f:
            old={(r['run'],r['method'],r['actual']):r['predicted'] for r in csv.DictReader(f)}
        for i,p in enumerate(paths):
            for m,name in enumerate(MODELS):
                logs.append([s,p.name,name,KS[chosen[i,m]],8*(len(x)-1),*val[i,m]])
                for j,k in enumerate(KS+['adaptive']):
                    for l,g in enumerate(pred[i,m,j]):
                        if m==0 and k in (100,500,2000):
                            assert old[p.name,f'top{k}_5s',labels[l]]==labels[g]
                        records.append([s,p.name,name,k,labels[l],labels[g]])
        print(s,np.round(100*scores[-1][:,[2,-1]],2),flush=True)
    A=np.stack(scores)
    save(D,'predictions','subject run model k actual predicted',records)
    save(D,'selection','subject run model selected inner_total '+' '.join(f'correct_{k}' for k in KS),logs)
    save(D,'accuracy','model k S1 S2 S3 S4 S5 S6 mean sd',
         [[name,k,*v,v.mean(),v.std(ddof=1)] for m,name in enumerate(MODELS)
          for j,k in enumerate(KS+['adaptive']) for v in [A[:,m,j]]])
    pairs=[('raw_adaptive','raw_100',A[:,0,-1],A[:,0,2]),('both_adaptive','raw_adaptive',A[:,3,-1],A[:,0,-1]),('both_adaptive','both_100',A[:,3,-1],A[:,3,2])]
    rows=[[a,b,*test(x,y)] for a,b,x,y in pairs]
    idx=np.argsort([r[-1] for r in rows])
    prev=0.
    for rank,i in enumerate(idx):
        prev=max(prev,min(1.,rows[i][-1]*(len(idx)-rank)))
        rows[i].append(prev)
    save(D,'paired','model baseline S1 S2 S3 S4 S5 S6 delta p holm',rows)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,help='Optional trusted locally extracted .npy arrays')
    main(parser.parse_args().cache)
