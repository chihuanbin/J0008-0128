"""Vector figures from the tabulated calculations."""
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator,FixedLocator,NullLocator
from matplotlib.lines import Line2D
from audit import from_record
from core import *
import pandas as pd
import json
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9.3,'axes.titlesize':10.2,'axes.titleweight':'semibold','xtick.labelsize':8.2,'ytick.labelsize':8.2,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.75,'axes.grid':True,'axes.axisbelow':True,'grid.color':'#DFE5EA','grid.linewidth':.6,'pdf.fonttype':42,'legend.frameon':False,'legend.fontsize':8.1,'axes.titlepad':7,'text.color':'#1f3041','axes.labelcolor':'#1f3041','axes.edgecolor':'#42576c','xtick.color':'#344557','ytick.color':'#344557','mathtext.fontset':'dejavusans'})
blue='#175580';green='#007969';red='#bf4825';grey='#607080';pale='#c5e4df';ink='#203747'
figpath=Path('figures');figpath.mkdir(exist_ok=True)
def save(fig,name):
 fig.savefig(figpath/(name+'.pdf'),bbox_inches='tight',pad_inches=.055)
 plt.close(fig)
b=json.loads((R/'baseline.json').read_text())
p=from_record(b['point']);q=from_record(b['match'])
rvtab=pd.read_csv(R/'rv_predictions.csv');altab=pd.read_csv(R/'al_predictions.csv')
rt=rvtab.bjd-t0;at=altab.bjd-t0
rvs=pd.read_csv(R/'rvs_predictions.csv')
def base():
 fig,axs=plt.subplots(3,2,figsize=(7.05,4.8),gridspec_kw={'height_ratios':[1.3,1,1]},sharex='col')
 fig.subplots_adjust(wspace=.32,hspace=.21)
 t=np.linspace(0,4390,1200)
 v=analytic(p,t)[2]+b['point']['gamma']
 ax=axs[0,0];ax.plot(t,v,color=blue,lw=1.4)
 ax.plot(t,positions(q,(80,0,0,0,1,0),t)[2]+b['match']['gamma'],color=red,dashes=(4,3),lw=1.15)
 ax.errorbar(rvs.bjd-t0,rvs.rv_kms,rvs.rv_err_kms,fmt='^',markerfacecolor='white',markersize=3.1,color=grey,lw=.7,zorder=1)
 ax.errorbar(rt,yr-arm*b['point']['arm'],er,fmt='o',color=ink,markersize=3,lw=1)
 ax.set_title('(a)  Radial velocity',loc='left'); ax.set_ylabel(r'RV (km s$^{-1}$)')
 ax=axs[0,1];ex=Experiment(); ast=X@np.array([b['point'][k] for k in ['dra','ddec','pmra','pmdec']])+pf*b['point']['parallax']
 ast0=ex.A@ast;ast0=ast0[np.argsort(ex.A@ta)]
 ax.vlines(at,0,altab.point-ast0,color='#c1d1de',lw=.9)
 ax.plot(at,altab.point-ast0,'o',mfc='white',mec=blue,ms=5)
 ax.errorbar(at,altab.al-ast0,altab.err,fmt='o',ms=2.3,color=ink,lw=.7)
 ax.set_title('(b)  Gaia along-scan motion',loc='left'); ax.set_ylabel('Orbit (mas)')
 for k in range(2):
  ax=axs[1,k];ax.axhline(0,color=grey,lw=.7)
  if k==0:ax.errorbar(rt,yr-rvtab.point,er,fmt='o',ms=3,color=blue,lw=.8);ax.set_ylabel(r'O $-$ P (km s$^{-1}$)')
  else:ax.errorbar(at,1000*(altab.al-altab.point),1000*altab.err,fmt='o',ms=3,color=blue,lw=.8);ax.set_ylabel(r'O $-$ P ($\mu$as)')
  ax=axs[2,k];ax.axhline(0,color=grey,lw=.7);x,y=(rt,rvtab.diff_ms) if k==0 else (at,altab.diff_uas)
  ax.vlines(x,0,y,color=red,lw=.8)
  ax.plot(x,y,'o',ms=3,color=red)
  ax.set_ylabel(r'T $-$ P (m s$^{-1}$)' if k==0 else r'T $-$ P ($\mu$as)')
  ax.set_xlabel('Days from first ground-based RV')
  if k==0:ax.set_xticks([0,1000,2000,3000,4000]);ax.set_xlim(-130,4550)
  else:ax.set_xticks([500,1000,1500,2000]);ax.set_xlim(320,2330)
 save(fig,'measurements')
def gridfig():
 fig,a=plt.subplots(1,2,figsize=(7.08,2.88));fig.subplots_adjust(wspace=.31)
 grid=pd.read_csv(R/'grid.csv').query('family=="period"')
 ax=a[0]
 for key,color,txt in [('D_shared',red,'Shared outer elements'),('D',green,'Six elements refitted')]:
  z=grid.groupby('pin')[key].agg(['min','median','max']).reset_index()
  ax.fill_between(z.pin,z['min'],z['max'],color=color,alpha=.2,lw=.2)
  ax.plot(z.pin,z['median'],'.-',c=color,ms=4,lw=1.3,label=txt)
 ax.axhline(ndtri(.8)-ndtri(.05),c=grey,ls='--',lw=.9)
 ax.text(119,3.15,'80% power threshold',ha='right',fontsize=7.7,color=grey)
 ax.set_yscale('log'); ax.set_ylim(.011,110);ax.set_ylabel('Joint separation  $D$');ax.set_title('(a)  What survives the orbit fit?',loc='left')
 ax.text(63,36,'Shared orbit',color=red,fontsize=8.5);ax.text(73,.093,'Refitted orbit',color=green,fontsize=8.5)
 ax=a[1];s=pd.read_csv(R/'period_shift.csv')
 ax.fill_between(s.pin,s['min'],s['max'],color=pale,label='12-phase range')
 ax.plot(s.pin,s['mean'],'o',mfc=green,mec='white',mew=.3,ms=4.3,label='Phase mean')
 ax.plot(s.pin,s.pred,lw=1.2,color=ink,ls='--',label='Quadrupole estimate')
 ax.set_ylim(-.5,19);ax.set_yticks([0,4,8,12,16])
 ax.set_title('(b)  Outer-period adjustment',loc='left');ax.set_ylabel(r'$P_{\rm T,osc}-P_{\rm P}$ (days)')
 ax.legend(loc='upper left',handlelength=2.3,labelspacing=.45)
 for ax in a:
  ax.set_xlim(6,124);ax.set_xticks([10,30,50,70,90,110]);ax.set_xlabel('Inner period (days)')
 save(fig,'periods')
def tilt():
 g=pd.read_csv(R/'grid.csv').query('family=="orientation"')
 fig,a=plt.subplots(1,2,figsize=(7.06,2.74));fig.subplots_adjust(wspace=.3)
 for k,(key,lab,title) in enumerate([('D','Joint separation  $D$','(a)  Orientation dependence'),('power_pct','Power ceiling (%)','(b)  At 5% false-positive rate')]):
  ax=a[k]; z=g.groupby('tilt')[key].agg(['min','median','max']).reset_index()
  if k==0:
   for var,col,shape,legend in [('Dr',blue,'o','Ground RV'),('Da',red,'s','Gaia AL')]:
    y=g.groupby('tilt')[var].median()
    ax.plot(y.index,y.values,shape+'--',ms=3,lw=1,c=col,label=legend)
   ax.plot(z.tilt,z['median'],'D-',lw=1.5,color=green,ms=3.6,label='Joint')
   ax.set_ylim(0,.64);ax.legend(loc='upper center',ncol=3,columnspacing=.7,handlelength=1.5,fontsize=7.7)
  else:
   ax.fill_between(z.tilt,z['min'],z['max'],color=pale,label='Sampled range')
   ax.plot(z.tilt,z['median'],'o-',color=green,lw=1.3,ms=3.8,label='Median')
   ax.axhline(5,color=grey,ls='--',lw=.9);ax.set_ylim(4,18.6)
   ax.legend(loc='upper center',ncol=2,columnspacing=.8,handlelength=1.6)
  ax.set_ylabel(lab);ax.set_title(title,loc='left')
  ax.set_xticks(np.arange(0,181,30));ax.set_xlim(-4,184);ax.set_xlabel('Initial mutual inclination (deg)')
 save(fig,'orientation')
base();gridfig();tilt()
