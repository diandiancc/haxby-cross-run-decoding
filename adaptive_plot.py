"""Plot fixed feature counts separately from nested validation results."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
d=Path(__file__).resolve().parent/'adaptive'
rows=list(csv.DictReader((d/'accuracy.csv').open()))
colors=['#425e75','#8699a3','#a96821','#00746f','#7055a0']
names=['Euclidean','Run centering','Covariance','Both corrections','Ridge']
keys=['raw','center','cov','both','ridge']
ks=['25','50','100','200','500','1000','2000']
fig,axs=plt.subplots(1,2,figsize=(12,4.7),gridspec_kw={'width_ratios':[1.25,1]})
a,b=axs
for ax in axs:
    ax.spines[['top','right','left','bottom']].set_visible(False)
    ax.tick_params(length=0,pad=5,colors='#273d4b')
    ax.set_axisbelow(True)
for i,key in enumerate(keys):
    m={r['k']:r for r in rows if r['model']==key}
    a.plot(range(7),[float(m[t]['mean']) for t in ks],color=colors[i],marker=['o','s','^','D','v'][i],linestyle=['-','--','--','-',':'][i],lw=2,ms=5,label=names[i])
    row=m['adaptive']
    v=np.array([float(row[f'S{j}']) for j in range(1,7)])
    y=4-i
    b.hlines(y,v.min(),v.max(),color=colors[i],alpha=.55,lw=2)
    b.scatter(v,np.linspace(-.11,.11,6)+y,s=23,color=colors[i],alpha=.55)
    b.scatter(v.mean(),y,marker='D',color=colors[i],edgecolor='white',zorder=4,s=74)
    b.text(1.02,y,f'{v.mean():.2%}',va='center',color=colors[i],fontweight='bold')
a.set(xticks=range(7),xticklabels=ks,ylim=(.55,1.015),yticks=np.arange(.6,1.01,.1),xlabel='Voxels retained per training fold')
a.grid(axis='y',color='#e6e9ed')
a.yaxis.set_major_formatter(PercentFormatter(1))
a.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,-.45),frameon=False,fontsize=9)
b.set(yticks=range(5),yticklabels=names[::-1],xticks=[.6,.7,.8,.9,1],xlim=(.56,1.12),ylim=(-.5,4.5),xlabel='Held-out accuracy')
b.xaxis.set_major_formatter(PercentFormatter(1))
b.grid(axis='x',color='#e6e9ed')
a.set_title('A   Fixed voxel counts',loc='left',fontsize=13,fontweight='bold',color='#17324b',pad=14)
b.set_title('B   Count selected by inner validation',loc='left',fontsize=13,fontweight='bold',color='#17324b',pad=14)
b.text(0,-.26,'Dots show individual participants.\nDiamonds show their equal-weight mean.',transform=b.transAxes,ha='left',va='top',color='#425e75',fontsize=10)
fig.subplots_adjust(left=.06,right=.98,top=.88,bottom=.30,wspace=.37)
for ext in ['pdf','png']:fig.savefig(d/f'comparison.{ext}',dpi=150)
