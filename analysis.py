"""Exact matched fits, observed fits, sensitivity tests and per-observation ledgers."""
from core import *
from scipy.stats import chi2
from scipy.optimize import brentq
import pandas as pd
import json
def frow(p,b):
 return dict(zip(['P','e','omega_deg','lambda_deg','i_deg','Omega_deg','Mgiant','gamma','arm','dra','ddec','pmra','pmdec','parallax'],[*fmt(p),*b]))
def metrics(ex,r):
 return dict(Qrv=sq(r[:ex.n]),Qal=sq(r[ex.n:]),Qtot=sq(r))
def basic(ex,mdark=2):
 p,r,mu,b,sol=ex.fit()
 if mdark!=2:
  p[-1]=(mdark/2)**1.5*(p[-1]+2)-mdark
  r,mu,b=ex.profile(p,dm=mdark,extra=True)
 return p,r,mu,b,sol
def pairing(ex,inn,mdark=2,free=6):
 p,r,mu,b,sol=basic(ex,mdark)
 q,d,nu,h,fit=ex.fit(inn,p,mu,free,mdark)
 return (p,r,mu,b),(q,d,nu,h),fit
def report(ex,inn,mdark=2,free=6):
 (p,r,mu,b),(q,d,nu,h),fit=pairing(ex,inn,mdark,free)
 ini=ex.profile(p,inn,mu,dm=mdark)
 return dict(Nrv=ex.n,Nal=len(d)-ex.n,Mdark=mdark,Mgiant=p[6],iP_deg=np.rad2deg(p[4]),iT_deg=np.rad2deg(q[4]),
             initial=sq(ini)**.5,Dr=sq(d[:ex.n])**.5,Da=sq(d[ex.n:])**.5,D=sq(d)**.5,power=power(sq(d)**.5),
             QP=sq(r),QT=sq(r+d),MgiantT=q[-1],converged=fit.success)
def rvscheck(p,q,inn,b,h):
 tab=pd.read_csv(D/'rvs.csv')
 t=tab.bjd.values-t0
 pv=analytic(p,t)[2]+b[0];tv=positions(q,inn,t)[2]+h[0]
 tab['point_kms']=pv;tab['triple_kms']=tv
 tab.to_csv(R/'rvs_predictions.csv',index=False)
 out=[]
 for sel in (np.ones(len(t),bool),tab.nss_used==1):
  y=tab.rv_kms.values[sel];e=tab.rv_err_kms.values[sel];pr=pv[sel];te=tv[sel]
  m=lambda v:np.average(v,weights=e**-2)
  score=lambda v:sq((v-m(v))/e)
  out.append(dict(N=len(y),zpP=m(y-pr),zpT=m(y-te),Q_P=score(y-pr),Q_T=score(y-te),D=score(te-pr)**.5,D_fixed=sq((te-pr)/e)**.5))
 return out
def write_baseline():
 ex=Experiment()
 inn=(80,0,0,0,1,0)
 (p,r,mu,b),(q,d,nu,h),fit=pairing(ex,inn)
 pp,rr,mm,bb,ss=ex.fit(inn,q,free=6)
 pv,rvv,mv,bv,sv=ex.fit(inn,q,free=7)
 a=dict(point=frow(p,b)|metrics(ex,r),match=frow(q,h)|metrics(ex,r+d),matched_D=report(ex,inn),
    fit_to_y_fixed_Mg=frow(pp,bb)|metrics(ex,rr),fit_to_y_free_Mg=frow(pv,bv)|metrics(ex,rvv),
    q95=chi2.ppf(.95,69),q95rv=chi2.ppf(.95,29),
    sig_i_deg=np.degrees(np.sqrt(pinv(ex.fit()[4].jac.T@ex.fit()[4].jac)[4,4])),
    rvs=rvscheck(p,q,inn,b,h))
 # Compare common means with shared calibration and parallax, holding their distinct nonlinear parameters.
 v,o=observable(q,inn);tm=v+Z@b[:2];am=X@b[2:6]+b[6]*(pf+o)
 a['D_all_linear_shared']=np.sqrt(sq((tm-mu[0])/er)+sq(ex.W@(am-mu[1])))
 a['D_only_delta_shared']=np.sqrt(sq((nu[0]-mu[0]+arm*(b[1]-h[1]))/er)+sq(d[31:]))
 rvtab=pd.DataFrame(rv)
 rvtab['point']=mu[0];rvtab['triple']=nu[0];rvtab['triple_directfit']=mm[0]
 rvtab['diff_ms']=1000*(nu[0]-mu[0])
 rvtab.to_csv(R/'rv_predictions.csv',index=False)
 tt=ex.A@(ta+t0)
 table=pd.DataFrame(dict(transit_id=transit[first],bjd=tt,n_ccd=np.bincount(tid),scan_deg=np.rad2deg(ex.A@theta),al=ex.A@ya,err=ex.sig,point=ex.A@mu[1],triple=ex.A@nu[1],triple_directfit=ex.A@mm[1],diff_uas=1000*(ex.A@(nu[1]-mu[1])),pf=ex.A@pf))
 table=table.sort_values('bjd');table.to_csv(R/'al_predictions.csv',index=False)
 a['rms_ms']=np.sqrt(np.mean(rvtab.diff_ms**2));a['rms_uas']=np.sqrt(np.mean(table.diff_uas**2))
 a['max_ms']=np.max(abs(rvtab.diff_ms));a['max_uas']=np.max(abs(table.diff_uas))
 a['al_sigma_median_uas']=np.median(ex.sig)*1000
 a['K_kms']=axis(p[0],p[-1]+2)*2/(p[-1]+2)*np.sin(p[4])*tw/p[0]/np.sqrt(1-p[1]**2)*kms
 a['m1p25_dark']=brentq(lambda m:(m/2)**1.5*(p[-1]+2)-m-1.25,1,2.5)
 (R/'baseline.json').write_text(json.dumps(a,indent=2,default=float))
 print(json.dumps(a,indent=2,default=float),flush=True)
 return a
def stress(a):
 inn=(80,0,0,0,1,0)
 rows=[]
 for label,config,dm,free in [
 ('nominal',{},2,6),('same_plane',{},2,4),('free_Mg',{},2,7),
 ('rho05',{'rho':.5},2,6),('rho1',{'rho':1.},2,6),
 ('published_jitter',{'al_jitter':.009194243},2,6),
 ('rv_137',{'jitter':.136923},2,6),
 ('no_MRS',{'use_rv':arm==0},2,6),('no_NOT',{'use_rv':rv['instrument']!='NOT'},2,6),
 ('no_arm_term',{'contrast':False},2,6),
 ('all_CCD',{'binning':False},2,6),
 ('low_mass',{},a['m1p25_dark'],6),('dark_2p2',{},2.2,6)]:
  ex=Experiment(**config)
  row=report(ex,inn,dm,free)
  print(label,row,flush=True);rows.append(dict(scenario=label,**row))
 pd.DataFrame(rows).to_csv(R/'sensitivity.csv',index=False)
def controls():
 ex=Experiment()
 p,r,mu,b,sol=ex.fit()
 rows=[]
 for pin in [10,20,30,80,120]:
  inn=(pin,0,0,0,1,0)
  for f in [0,1,4,6]:
   if f==0:d=ex.profile(p,inn,mu);q=p
   else:q,d,_,_,_=ex.fit(inn,p,mu,f)
   rows.append(dict(pin=pin,n_free_outer=f,D=sq(d)**.5,Dr=sq(d[:31])**.5,Da=sq(d[31:])**.5,Pout=q[0],power=power(sq(d)**.5)))
 pd.DataFrame(rows).to_csv(R/'ablation.csv',index=False)
if __name__=='__main__':
 a=write_baseline()
 stress(a)
 controls()
