"""Within-participant voxel selection. Execute after python3 download.py --all."""
import csv,itertools
import numpy as np
from decode import base,blocks,files
out=base/'metrics'
out.mkdir(exist_ok=True)
K=(100,500,2000)
methods=['D','R','mix25','mix50','mix75','Dcover','mixCover']
models=['euclid','both','ridge']
Y=np.arange(8)
u,v=np.triu_indices(8,1)
def save(name,fields,rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(fields.split());w.writerows(rows)
def norm(x):
    z=x-x.mean(-2,keepdims=True)
    return z/np.maximum(np.linalg.norm(z,axis=-2,keepdims=True),1e-12)
def shares(c):
    b=(c[u]-c[v])**2
    return b/b.sum(0)
def cover(order,score,c):
    pool=order[:4000]
    B=shares(c[:,pool])
    weight=np.exp(.5*score[pool])
    pre=np.ones(28); chosen=[]
    for i in range(max(K)//25):
        gain=((1/pre)@B)*weight
        j=np.argpartition(-gain,24)[:25]
        assert np.min(gain[j])>0
        chosen.extend(pool[j])
        weight[j]=0
        pre+=B[:,j].sum(axis=1)
    return np.array(chosen)
def select(x):
    m=len(x)
    c=x.mean(0)
    d=c.var(0)/(x.var(0).mean(0)+1e-6)
    ok=np.flatnonzero(d>0)
    c=c.astype(float)
    p=norm(x[:,:,ok].astype(float))
    r=((p.sum(0)**2).sum(0)-(p*p).sum((0,1)))/(m*(m-1))
    # Independent formula check for the most discriminative voxel.
    j=d[ok].argmax()
    assert np.isclose(r[j],np.mean([(a[:,j]@b[:,j]) for a,b in itertools.combinations(p,2)]))
    def rank(z):
        a=np.empty(len(z));a[np.argsort(-z,kind='stable')]=np.arange(1,len(z)+1)
        return -np.log(a)
    A=rank(d[ok]);B=rank(r)
    rankings={}
    for key,w in zip(methods[:5],[1.,0.,.25,.5,.75]):
        score=w*A+(1-w)*B
        order=np.argsort(-score,kind='stable')
        rankings[key]=ok[order[:max(K)]]
        if key in ('D','mix50'):
            rankings['Dcover' if key=='D' else 'mixCover']=ok[cover(order,score,c[:,ok])]
    return rankings,c
def classify(tr,q):
    c=tr.mean(0)
    eu=(2*q@c.T-(c*c).sum(1)).argmax(1)
    X=tr.reshape(-1,tr.shape[-1])
    mu=X.mean(0);X=X-mu
    G=X@X.T;G.flat[::len(G)+1]+=.1*np.trace(G)/len(G)
    ridge=((q-mu)@X.T@np.linalg.solve(G,np.tile(np.eye(8),(len(tr),1)))).argmax(1)
    z=tr-tr.mean(1,keepdims=True)
    c=z.mean(0);R=(z-c).reshape(X.shape)
    H=R@R.T;H.flat[::len(H)+1]+=np.trace(H)/X.shape[1]
    w=c-np.linalg.solve(H,R@c.T).T@R
    both=(2*(q-q.mean(0))@w.T-(c*w).sum(1)).argmax(1)
    return [eu,both,ridge]
def main():
    predictions=[];diagnostics=[];all_acc=[]
    for s in range(1,7):
        paths=[p for p in files if p.name.startswith(f'sub-{s}_') and p.name.endswith('.gz')]
        assert len(paths)==(11 if s==5 else 12)
        pairs=[blocks(p) for p in paths]
        labels=pairs[0][1]
        assert all(l==labels for _,l in pairs)
        x=np.stack([a[:,1] for a,_ in pairs]);del pairs
        hits=np.zeros((len(methods),3,3))
        for i,path in enumerate(paths):
            train=x[np.arange(len(x))!=i]
            rankings,c=select(train)
            for h,name in enumerate(methods):
                assert len(np.unique(rankings[name]))==max(K)
                for j,k in enumerate(K):
                    ids=rankings[name][:k]
                    tr=train[:,:,ids].astype(float);q=x[i][:,ids].astype(float)
                    for z,g in enumerate(classify(tr,q)):
                        hits[h,j,z]+=(g==Y).sum()
                        predictions.extend([s,path.name,name,k,models[z],labels[t],labels[g[t]]] for t in Y)
                    # Test labels enter this descriptive check only after selection.
                    sim=(norm(q)*norm(tr.mean(0))).sum(0).mean()
                    mass=shares(c[:,ids]).sum(1)
                    overlap=len(np.intersect1d(ids,rankings['D'][:k]))/k
                    diagnostics.append([s,path.name,name,k,overlap,sim,mass.std()/mass.mean()])
        all_acc.append(hits/(8*len(paths)))
        print(s,np.round(all_acc[-1][:,1,1],4),flush=True)
    a=np.stack(all_acc)
    save('predictions','subject run method k model actual predicted',predictions)
    save('diagnostics','subject run method k overlap_D heldout_r pair_cv',diagnostics)
    save('accuracy','method k model S1 S2 S3 S4 S5 S6 mean sd',[[name,k,model,*b,b.mean(),b.std(ddof=1)] for h,name in enumerate(methods) for j,k in enumerate(K) for z,model in enumerate(models) for b in [a[:,h,j,z]]])
    signs=np.array(list(itertools.product([-1,1],repeat=6)))
    rows=[]
    for left,right in [('mix50','D'),('mixCover','mix50'),('mixCover','Dcover')]:
        delta=a[:,methods.index(left),1,1]-a[:,methods.index(right),1,1]
        p=np.mean(abs(signs@delta)>=abs(delta.sum())-1e-9)
        rows.append([left,right,*delta,delta.mean(),p])
    prev=0
    for j,i in enumerate(np.argsort([r[-1] for r in rows])):
        prev=max(prev,min(1,rows[i][-1]*(3-j)))
        rows[i].append(prev)
    save('tests','left right S1 S2 S3 S4 S5 S6 delta p holm',rows)
if __name__=='__main__':main()
