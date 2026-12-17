"""Offline Haxby decoding, Python 3.9+ and NumPy. Only for OpenNeuro ds000105."""
from pathlib import Path
import csv, gzip, struct, hashlib
import numpy as np
base = Path(__file__).resolve().parent
files = {base/k: h for k,n,h in (s.split('\t') for s in (base/'files.tsv').read_text().splitlines())}
def read(p):
    b = p.read_bytes()
    if hashlib.md5(b).hexdigest()!=files[p]:
        raise ValueError(str(p))
    return b

def blocks(p):
    b=gzip.decompress(read(p))
    dims=struct.unpack_from('<8h',b,40)
    assert dims[0]==4 and struct.unpack_from('<hh',b,70)==(4,16)
    offset,slope,intercept=struct.unpack_from('<3f',b,108)
    assert slope in (0,1) and intercept==0
    x=np.frombuffer(b,dtype='<i2',offset=int(offset)).reshape(dims[4],-1).astype('f')
    assert x.shape[1]==np.prod(dims[1:4])
    avg=x.mean(0)
    mask=avg>0.3*np.percentile(avg,98)
    t=np.arange(len(x),dtype='f')
    t-=t.mean()
    x-=avg
    x-=t[:,None]*((t@x)/(t@t))
    x/=np.maximum(x.std(0),1)
    x[:,~mask]=0
    events=list(csv.DictReader(read(p.with_name(p.name.replace('bold.nii.gz','events.tsv'))).decode().splitlines(),delimiter='\t'))
    labels=sorted(set(e['trial_type'] for e in events))
    assert len(labels)==8
    windows=[]
    for name in labels:
        times=[float(e['onset']) for e in events if e['trial_type']==name]
        assert len(times)==12 and max(times)-min(times)<25
        dt=np.arange(len(x))*2.5-min(times)
        windows.append([x[(dt>=lag)&(dt<lag+20)].mean(0) for lag in (0,5)])
    a=np.asarray(windows)
    assert np.isfinite(a).all()
    return a,labels

def evaluate(a):
    for i in range(len(a)):
        for lag in (0,1):
            train=a[np.arange(len(a))!=i,:,lag,:]
            test=a[i,:,lag,:]
            centers=train.mean(0)
            f=centers.var(0)/(train.var(0).mean(0)+1e-6)
            idx=np.argsort(-f,kind='stable')[:500]
            for method,j in [('top500_5s' if lag else 'top500_0s',idx)]+([('all_5s',slice(None))] if lag else []):
                c=centers[:,j]
                yield i,method,(2*test[:,j]@c.T-(c*c).sum(1)).argmax(1)

def main():
    rows=[]
    summary=[]
    for sub in range(1,7):
        paths=[p for p in files if p.name.startswith(f'sub-{sub}_') and p.name.endswith('.gz') and p.exists() and p.with_name(p.name.replace('bold.nii.gz','events.tsv')).exists()]
        if not paths: continue
        samples,labels=zip(*(blocks(p) for p in paths))
        assert all(l==labels[0] for l in labels)
        print(sub,len(paths),labels[0],flush=True)
        if len(paths)<3: continue
        scores={}
        for i,m,pred in evaluate(np.stack(samples)):
            scores.setdefault(m,[]).append(np.mean(pred==np.arange(8)))
            for k,j in enumerate(pred):
                rows.append([sub,paths[i].name,m,labels[0][k],labels[0][j]])
        for m,v in scores.items():
            summary.append([sub,len(paths),m,round(float(np.mean(v)),6)])
            print(summary[-1],flush=True)
    if rows:
        for name,cols,data in [('predictions','subject run method actual predicted',rows),('scores','subject runs method accuracy',summary)]:
            with (base/(name+'.csv')).open('w',newline='') as out:
                w=csv.writer(out)
                w.writerow(cols.split())
                w.writerows(data)
if __name__=='__main__': main()
