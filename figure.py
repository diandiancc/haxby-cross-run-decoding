from pathlib import Path
import csv, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
out=Path(__file__).resolve().parent/'results'
data={r['method']:np.array([float(r[f'S{i}']) for i in range(1,7)]) for r in csv.DictReader((out/'summary.csv').open())}
fig,ax=plt.subplots(1,2,figsize=(11,4.5),gridspec_kw={'width_ratios':[1.45,1]})
navy='#17324b'; teal='#007d76'
for a in ax:
    a.spines[['top','right','left']].set_visible(False)
    a.tick_params(length=0,pad=6,colors=navy)
    a.set_axisbelow(True)
methods=['all_0s','position','all_5s','ridge_5s','top2000_5s','top500_0s','top500_5s','top100_5s']
names=['All voxels, no lag','Position only','All voxels','Ridge, all voxels','2,000 voxels','500 voxels, no lag','500 voxels','100 voxels']
a=ax[0]
for i,k in enumerate(methods):
    v=data[k]
    a.plot([v.min(),v.max()],[i,i],color='#a8bfc7',lw=2)
    a.scatter(v,i+np.linspace(-.1,.1,6),s=16,color='#7798a6')
    a.scatter(v.mean(),i,s=62,marker='D',color=teal,zorder=4)
    a.text(.97,i,f'{v.mean():.1%}',ha='right',va='center',color=navy,fontsize=10)
a.axvline(.125,ls='--',lw=1,color='#b96b3e')
a.set(yticks=range(8),yticklabels=names,xlim=(0,1),ylim=(-.6,7.6),xticks=np.arange(0,1,.2))
a.grid(axis='x',color='#ecf0f2')
a.xaxis.set_major_formatter(PercentFormatter(1))
a.set_title('A    Accuracy by model',loc='left',color=navy,weight='bold',pad=14)
a=ax[1]
x=np.arange(3)
mat=np.stack([data[k] for k in ['top100_5s','top500_5s','top2000_5s']])
a.grid(axis='y',color='#ecf0f2')
a.plot(x,mat,color='#9bb2c0',lw=1,marker='o',ms=3)
a.plot(x,mat.mean(1),color=teal,lw=2.5,marker='D')
a.set(ylim=(.3,.9),xlim=(-.15,2.15),xticks=x,xticklabels=['100','500','2,000'],xlabel='Voxels retained per fold')
a.yaxis.set_major_formatter(PercentFormatter(1))
a.set_title('B    Feature count sensitivity',loc='left',color=navy,weight='bold',pad=14)
fig.subplots_adjust(left=.16,right=.97,wspace=.25,top=.86,bottom=.22)
fig.text(.03,.025,'Six participants in gray, equal-weight mean in teal. Dashed line marks chance (12.5%). Centroid classifier and 5 s lag unless noted.',fontsize=9,color=navy)
fig.savefig(out/'accuracy.png',dpi=180)
fig.savefig(out/'accuracy.pdf')
