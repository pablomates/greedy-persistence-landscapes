"""Vector artwork for the Springer manuscript. Run after experiments.py."""
import json
import numpy as np
import experiments as e
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter
from pathlib import Path
out=Path(__file__).resolve().parent.parent / "figures"; out.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'sans-serif','font.size':8,'axes.labelsize':8,'axes.titlesize':8,'legend.fontsize':7.3,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'pdf.fonttype':42,'ps.fonttype':42,'axes.grid':True,'grid.color':'#dddddd','grid.linewidth':.45,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#17191c','xtick.color':'#17191c','ytick.color':'#17191c','lines.linewidth':1.1,'lines.markersize':3.7,'savefig.pad_inches':.045})
ink='#172430'
cols=dict(zip(['OGA','COGA','GAFR','CGAFR','PGA','WGA','WCGA','RGA'],['#00519e','#743390','#00724f','#744329','#ac4100','#9a1652','#405468','#454600']))
def get(k):return json.loads((e.RES/(k+'.json')).read_text())
def letter(ax,i):ax.text(.0,1.055,'('+chr(97+i)+')',weight='bold',transform=ax.transAxes)
def save(fig,i):
 for fmt in ['pdf','eps']:fig.savefig(out/f'Fig{i}.{fmt}',bbox_inches='tight',facecolor='white')
 plt.close(fig)
def ticks(ax,ms):
 ax.set_xscale('log',base=2);ax.xaxis.set_major_locator(FixedLocator(ms));ax.xaxis.set_major_formatter(FixedFormatter([str(m) for m in ms]))
def legend(fig,ax,n,offset=0):
 h,l=ax.get_legend_handles_labels();fig.legend(h,l,ncol=n,loc='upper center',bbox_to_anchor=(.5,offset),columnspacing=1.1,handlelength=2.1,handletextpad=.45)
def curve(ax,x,y,m,**kw):ax.plot(x,y,color=cols[m],marker=e.MRK[m],label=m,**kw)
dg,y,B=e.load('SHAPES')
_,_,_,clouds=e.data.shapes()
T=B.Ts[1]; H=e.Blocks([T],200,40); dn=H.dictionary();g=H.grids[0]
i=int(np.flatnonzero(y==2)[0]);X,M,cl=H.signals([[dg[1][i]]]);d=cl[0][0]
r=e.greedy(X,dn.atoms,'OGA',4,record=[4])
A=(dn.atoms@r.codes[4].toarray().T)[:,0]/np.sqrt(g[1])
fig,axs=plt.subplots(2,2,figsize=(4.86,3.8),layout='constrained')
a,b,c,h=axs.flat
for j,ax in enumerate(axs.flat):letter(ax,j)
P=np.asarray(clouds[i],float);a.scatter(*P.T,s=3,color=cols['OGA'],linewidths=0);a.set_aspect('equal',adjustable='datalim');a.set(xlabel='Horizontal position',ylabel='Vertical position')
hi=max(d[:,1])*1.1;b.scatter(*d.T,s=10,color=cols['OGA']);b.plot([0,hi],[0,hi],color=ink,lw=.7);b.set(xlabel='Birth',ylabel='Death',xlim=(0,hi),ylim=(0,hi))
for j,lay in enumerate(e.landscape_layers(d,g,3)):c.plot(g,lay,color=list(cols.values())[j],label=fr'$\lambda_{j+1}$',ls=['-','--',':'][j])
h.plot(g,e.aggregate_landscape(d,g),color=ink,label='Aggregate',lw=1.7);h.plot(g,A,color=cols['PGA'],ls='--',label='Four tents')
for ax,lab in [(c,'Layer height'),(h,'Sum of heights')]:
 ax.set(xlabel='Scale',ylabel=lab,xlim=(0,hi));ax.legend(loc='upper right',handlelength=1.2,borderpad=.05,fontsize=7)
h.set_ylim(top=0.36)
save(fig,1)
r=get('E1');fig,axs=plt.subplots(1,2,figsize=(4.9,2.38),sharey=True);fig.subplots_adjust(wspace=.14,left=.105,right=.985,top=.89,bottom=.22)
for j,(ax,row) in enumerate(zip(axs,r.values())):
 letter(ax,j); ms=np.arange(1,61)
 for k,m in enumerate(['PGA','WGA','RGA','GAFR','CGAFR','WCGA','OGA','COGA']):
  curve(ax,ms,row['methods'][m]['median'][1:],m,markevery=[0,1,2,4,8,15,29,59],ls=['-','--','-.',':'][k%4],mfc='white' if k%2 else cols[m])
 ax.plot(ms,row['bound_median'],'--',color=ink,label='Reference');ticks(ax,[1,2,4,8,16,32,60]);ax.set_yscale('log');ax.set_xlabel('Greedy steps')
axs[0].set_ylabel('Median relative error');legend(fig,axs[0],5,.035);save(fig,2)
r=get('sharp');ms=np.array([int(m) for m in r]);fig,ax=plt.subplots(figsize=(4.7,2.7));fig.subplots_adjust(right=.65,bottom=.19)
for k,m in enumerate(['RGA','PGA','GAFR','COGA','OGA']):
 curve(ax,ms,[v[m]/v['M'] for v in r.values()],m,ms=6-k*.6,mfc='none',ls=['-','--','-.',':','-'][k])
xx=np.arange(1,32.01,.1);ax.plot(xx,1/np.sqrt(1+xx),'--',color=ink,label='Upper bound');ax.plot(xx,1/np.sqrt(48*xx),':',color=ink,label='Lower bound');ticks(ax,ms);ax.set_yscale('log');ax.set(xlabel='Greedy steps',ylabel='Error divided by mass');ax.legend(loc='center left',bbox_to_anchor=(1,.5),fontsize=8);save(fig,3)
r=get('E3');fig,axs=plt.subplots(2,3,figsize=(4.94,3.88));fig.subplots_adjust(left=.1,right=.99,wspace=.37,hspace=.79,bottom=.15,top=.93)
ids=[np.flatnonzero(y==i)[1] for i in range(3)]
X,_,cl=H.signals([[dg[1][i] for i in ids]]);codes=e.greedy(X,dn.atoms,'COGA',6,record=[6]).codes[6]
for j,(a,b) in enumerate(axs.T):
 letter(a,j);letter(b,j+3)
 for k,m in enumerate(['COGA','CGAFR','OGA','PGA']):
  curve(a,range(1,11),r[m]['recovery'][str(j)],m,ms=3.0,markevery=(k%3,3),ls=['-','--','-.',':'][k])
 a.plot(range(1,11),r['COGA']['coverage'][str(j)],'--',color=ink,label='Coverage');a.set(xticks=[1,4,7,10],ylim=(-.05,1.06),yticks=[0,.5,1],xlabel='Steps')
 d=cl[0][j]; row=codes.getrow(j);idx=row.indices;wt=row.data/dn.norms[idx];pts=dn.params[idx,1:]
 hi=max(d[:,1].max(),pts[:,1].max())*1.14;b.plot([0,hi],[0,hi],color='#666666',lw=.6)
 b.scatter(*d.T,s=7,color='#52585e',lw=0);b.scatter(*pts.T,s=45*wt,facecolors='none',edgecolors=cols['COGA'],lw=1.1)
 b.set(xlim=(0,hi),ylim=(0,hi),xlabel='Birth');b.locator_params(nbins=3)
axs[0,0].set_ylabel('Matched fraction');axs[1,0].set_ylabel('Death');legend(fig,axs[0,0],5,.525);save(fig,4)
r=get('E5');fig,axs=plt.subplots(1,3,figsize=(4.98,2.5),sharey=True);fig.subplots_adjust(left=.095,right=.99,wspace=.15,bottom=.20,top=.9)
ms=[5,10,20,40]
for j,(ax,row) in enumerate(zip(axs,r.values())):
 letter(ax,j)
 for m in ['OGA','COGA']:
  for suf,ls in [('', '-'),(' smoothed','--')]:
   ax.plot(ms,[row[f'{m}-{i}'+suf][0] for i in ms],ls=ls,color=cols[m],marker=e.MRK[m],mfc='white' if suf else cols[m],label=m+suf)
 ax.plot(ms,[row[f'PCA-{i}'][0] for i in ms],':',marker='x',color=ink,label='PCA')
 ax.axhline(row['AL (full aggregate)'][0],ls='-.',color=cols['GAFR'],label='Aggregate')
 ax.axhline(row['PI (persistence image)'][0],ls=(0,(4,2,1,2,1,2)),color=cols['PGA'],label='Persistence image')
 ticks(ax,ms);ax.set(xlabel='Budget',ylim=(.49,1.01))
axs[0].set_ylabel('Mean accuracy');legend(fig,axs[0],4,.025);save(fig,5)
