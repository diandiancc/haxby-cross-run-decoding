"""Schedule-preserving randomization for centroid models. Refit feature selection each time."""
import sys
import numpy as np
from experiment import blocks,files,position,base
out=base/'results'
out.mkdir(exist_ok=True)
for s in map(int,sys.argv[1:] or range(1,7)):
    paths=[p for p in files if p.name.startswith(f'sub-{s}_') and p.name.endswith('.gz')]
    pairs=[blocks(p) for p in paths]
    order=np.stack([position(p,l) for p,(_,l) in zip(paths,pairs)])
    a=np.stack([v[:,1,:] for v,l in pairs])
    del pairs
    # Discard only columns identically zero in every block, never selected at positive scores.
    a=a[:,:,np.any(a!=0,axis=(0,1))].astype('d')
    n=len(a)
    rng=np.random.default_rng(51000+s)
    runs=np.arange(n)
    permutations=np.vstack([runs,rng.random((99,n)).argsort(1)])
    # Map each new category back to the original block in that run.
    source=np.take_along_axis(order[None,:,:],np.argsort(order[permutations],axis=2),axis=2)
    counts=np.zeros((len(source),2))
    means=a.mean(1)
    total=a.sum((0,1))
    sq=(a*a).sum((0,1))
    # Within each fold, total variance is invariant to labeling.
    var=np.stack([(sq-(v*v).sum(0))/(8*(n-1))-((total-v.sum(0))/(8*(n-1)))**2 for v in a])
    for r,idx in enumerate(source):
        x=a[runs[:,None],idx]
        sums=x.sum(0)
        for i in runs:
            c=(sums-x[i])/(n-1)
            between=c.var(0)
            f=between/(var[i]-between+1e-6)
            j=np.argpartition(-f,499)[:500]
            assert f[j].min()>0
            j=j[np.argsort(-f[j])]
            for col,k in enumerate((100,500)):
                h=c[:,j[:k]]
                g=(2*x[i][:,j[:k]]@h.T-(h*h).sum(1)).argmax(1)
                counts[r,col]+=np.sum(g==np.arange(8))
    np.savetxt(out/f'control{s}.txt',counts/(n*8),fmt='%.12f')
    print(s,counts[0]/(n*8),counts[1:].mean(0)/(n*8),flush=True)
