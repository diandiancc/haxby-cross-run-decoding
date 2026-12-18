"""Numerical check of the rank identity on training data only."""
from stability import *
def main():
    rows=[]
    for s in range(1,7):
        paths=[p for p in files if p.name.startswith(f'sub-{s}_') and p.name.endswith('.gz')]
        assert len(paths)==(11 if s==5 else 12)
        a=np.stack([blocks(p)[0][:,1,:] for p in paths])
        for i,path in enumerate(paths):
            x=a[np.arange(len(a))!=i].astype(float)
            m=len(x)
            x-=x.mean(1,keepdims=True)
            length=np.linalg.norm(x,axis=1)
            valid=(length>1e-12).all(0)
            z=x[:,:,valid]/length[:,None,valid]
            between=np.var(z.mean(0),axis=0)
            within=z.var(axis=0).mean(0)
            rr=sum((z[j]*z[l]).sum(0) for j,l in itertools.combinations(range(m),2))/(m*(m-1)/2)
            err=max(np.abs(8*m*between-(1+(m-1)*rr)).max(),np.abs(8*m*within-(m-1)*(1-rr)).max())
            assert err<1e-10
            d=between/(within+1e-6)
            idx=np.argsort(-d,kind='stable')
            ridx=np.argsort(-rr,kind='stable')
            rows.append([s,path.name,valid.sum(),err,*[len(np.intersect1d(idx[:k],ridx[:k]))/k for k in K]])
        print(s,max(r[3] for r in rows),flush=True)
    save('identity','subject run valid_voxels max_error top100 top500 top2000',rows)
if __name__=='__main__':main()
