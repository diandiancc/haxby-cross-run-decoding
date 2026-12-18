from report import load,out
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in ['Heiti SC','Songti SC','PingFang SC','Microsoft YaHei','Noto Sans CJK SC','SimHei']:
    if f in {p.name for p in font_manager.fontManager.ttflist}:break
else: f=None
zh=bool(f)
if zh:plt.rcParams['font.family']=[f,'DejaVu Sans']
plt.rcParams.update({'axes.unicode_minus':False,'pdf.fonttype':42,'font.size':10})
rows=load(out/'summary.csv')
acc=load(out/'accuracy.csv')
keys=['D','R','mix50','Dcover','mixCover']
labels=['D','R','M','D+C','M+C']
def metric(m,k,col):return float(next(r[col] for r in rows if r['method']==m and r['k']==str(k)))
def individual(m):
    r=next(r for r in acc if r['method']==m and r['k']=='500' and r['model']=='both')
    return np.array([float(r['S'+str(i)]) for i in range(1,7)])
fig,axes=plt.subplots(1,3,figsize=(11,3.05),gridspec_kw={'width_ratios':[1.05,1,1.07]})
navy='#193752';teal='#008379';amber='#b85029'
for a,title in zip(axes,['A   联合筛选相对 D 的变化','B   不重叠分半的选集重叠率','C   类别对覆盖带来的变化'] if zh else ['A   M minus D','B   Disjoint split overlap','C   M+C minus M']):
    a.set_title(title,loc='left',fontsize=11,color=navy,pad=12)
    a.spines[:].set_visible(False);a.set_axisbelow(True)
    a.grid(axis='y',color='#dce4e8',linewidth=.65)
    a.tick_params(length=0,pad=5,labelsize=9)
a,b,c=axes
x=np.arange(6)
d=100*(individual('mix50')-individual('D'))
a.axhline(0,color=navy,lw=.8)
a.bar(x,d,color=[teal if v>0 else amber for v in d],width=.6)
for i,v in enumerate(d):a.text(i,v+(.16 if v>=0 else -.16),f'{v:+.2f}' if v else '0',ha='center',va='bottom' if v>=0 else 'top',fontsize=8)
a.set(xticks=x,xticklabels=[f'S{i+1}' for i in x],ylim=(-3.1,3.1),yticks=[-2,0,2],ylabel='准确率差值（百分点）' if zh else 'Accuracy change (pp)')
h=np.array([100*metric(m,500,'split_overlap') for m in keys])
b.bar(labels,h,color=[navy,navy,teal,navy,teal],width=.65)
for i,v in enumerate(h):b.text(i,v+.6,f'{v:.1f}',ha='center',fontsize=8)
b.set(ylim=(0,43),yticks=[0,10,20,30,40],ylabel='重叠率（%）' if zh else 'Overlap (%)')
c.axhline(0,color=navy,lw=.8)
for col,l,color,m in zip(['euclid','both','ridge'],['欧氏','组合','岭回归'] if zh else ['Euclid','Both','Ridge'],[teal,navy,amber],['o','s','^']):
    y=[100*(metric('mixCover',k,col)-metric('mix50',k,col)) for k in (100,500,2000)]
    c.plot(range(3),y,marker=m,color=color,label=l)
c.set(xticks=range(3),xticklabels=['100','500','2000'],ylim=(-2.2,4.4),yticks=[-2,0,2,4],ylabel='准确率差值（百分点）' if zh else 'Accuracy change (pp)')
c.legend(loc='upper right',fontsize=8,frameon=False)
fig.subplots_adjust(left=.055,right=.985,bottom=.14,top=.83,wspace=.33)
for ext in ['pdf','png']:fig.savefig(out/('stability.'+ext),dpi=150)
print(f)
