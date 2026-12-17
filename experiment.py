"""Run from the directory containing decode.py. Requires NumPy only."""
import csv
import sys
from pathlib import Path
import numpy as np
from decode import base, files, blocks, read

def save(folder, name, header, rows):
    with (folder/(name+'.csv')).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)

def position(p,labels):
    rows=csv.DictReader(read(p.with_name(p.name.replace('bold.nii.gz','events.tsv'))).decode().splitlines(),delimiter='\t')
    rows=list(rows)
    return np.argsort([min(float(r['onset']) for r in rows if r['trial_type']==l) for l in labels])

def ridge_weights(K,idx,test):
    # One test fold. Center the training and test blocks on the training mean.
    A=K[np.ix_(idx,idx)]
    B=K[np.ix_(test,idx)]
    mu=A.mean(0)
    A=A-mu-mu[:,None]+mu.mean()
    B=B-mu-B.mean(1,keepdims=True)+mu.mean()
    return np.linalg.solve(A+np.eye(len(idx))*(0.1*A.trace()/len(idx)),B.T).T

def evaluate(a,order,subject):
    n=len(a)
    y=np.arange(8)
    truth=np.tile(y,(n,1))
    x=a[:,:,1,:].reshape(8*n,-1)
    K=(x@x.T).astype(float)
    rng=np.random.default_rng(20261217+subject)
    perm=np.concatenate([truth[None],rng.random((999,n,8)).argsort(2)])
    # Reassign intact stimulus sequences to scans, keeping category-by-position counts.
    indices=rng.random((999,n)).argsort(1)
    schedules=np.take_along_axis(order[indices],np.argsort(order)[None,:,:],axis=2)
    assert np.array_equal(np.take_along_axis(schedules,order[None,:,:],axis=2),order[indices])
    perm=np.concatenate([perm,schedules])
    Y=np.eye(8)[perm.reshape(len(perm),-1)]
    correct=np.zeros(len(perm))
    results={}
    for i in range(n):
        train=np.arange(n)!=i
        pred={}
        for lag in (0,1):
            tr=a[train,:,lag,:]
            te=a[i,:,lag,:]
            centers=tr.mean(0)
            f=centers.var(0)/(tr.var(0).mean(0)+1e-6)
            ranked=np.argsort(-f,kind='stable')
            for count in ([0,100,500,2000] if lag else [0,500]):
                j=ranked[:count] if count else slice(None)
                c=centers[:,j]
                key=('top'+str(count) if count else 'all')+('_5s' if lag else '_0s')
                pred[key]=(2*te[:,j]@c.T-(c*c).sum(1)).argmax(1)
        # Training labels are balanced, so the intercept is constant across classes.
        idx=np.flatnonzero(train.repeat(8))
        test=np.flatnonzero((~train).repeat(8))
        W=ridge_weights(K,idx,test)
        guesses=(W@Y[:,idx,:]).argmax(2)
        correct+=(guesses==perm[:,i,:]).sum(1)
        pred['ridge_5s']=guesses[0]
        # Tie break by alphabetical class index, never by the test label.
        mode=np.eye(8)[order[train]].sum(0).argmax(1)
        pred['position']=mode[np.argsort(order[i])]
        for key,g in pred.items():
            results.setdefault(key,[]).append(g)
    return {k:np.stack(v) for k,v in results.items()},correct/(n*8)

def run():
    out=base/'results'
    out.mkdir(exist_ok=True)
    subjects=[int(s) for s in sys.argv[1:]] or list(range(1,7))
    for sub in subjects:
        paths=[p for p in files if p.name.startswith(f'sub-{sub}_') and p.name.endswith('.gz')]
        assert len(paths)==(11 if sub==5 else 12)
        if not all(p.exists() for p in paths):
            print('Incomplete',sub,flush=True)
            continue
        pairs=[blocks(p) for p in paths]
        labels=pairs[0][1]
        assert all(l==labels for _,l in pairs)
        a=np.stack([v for v,_ in pairs])
        del pairs
        order=np.stack([position(p,labels) for p in paths])
        pred,acc=evaluate(a,order,sub)
        del a
        rows=[]
        for key,g in pred.items():
            for p,gg in zip(paths,g):
                rows.extend([sub,p.name,key,labels[k],labels[j]] for k,j in enumerate(gg))
        save(out,f'sub{sub}','subject run method actual predicted',rows)
        np.savetxt(out/f'null{sub}.txt',acc,fmt='%.12f')
        print(sub,len(paths),{k:round(float((g==np.arange(8)).mean()),4) for k,g in pred.items()},flush=True)
if __name__=='__main__':run()
