"""Exploratory disjoint split replication. No retraining on shared runs."""
from stability import *
def main():
    rows=[]
    for s in range(1,7):
        paths=[p for p in files if p.name.startswith(f'sub-{s}_') and p.name.endswith('.gz')]
        assert len(paths)==(11 if s==5 else 12)
        x=np.stack([blocks(p)[0][:,1,:] for p in paths])
        n=len(x);h=n//2
        rng=np.random.default_rng(20261218+s)
        seen=set()
        while len(seen)<20:
            order=rng.permutation(n)
            split=tuple(sorted([tuple(sorted(order[:h])),tuple(sorted(order[h:2*h]))]))
            if split in seen:continue
            seen.add(split)
            a,b=split
            assert not set(a)&set(b)
            left=select(x[list(a)])[0]
            right=select(x[list(b)])[0]
            for m in methods:
                for k in K:
                    common=len(np.intersect1d(left[m][:k],right[m][:k]))
                    rows.append([s,len(seen),','.join(str(i+1) for i in a),','.join(str(i+1) for i in b),m,k,common,common/k,common/(2*k-common)])
        print(s,flush=True)
    save('split','subject split left right method k common overlap jaccard',rows)
if __name__=='__main__':main()
