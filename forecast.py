"""Illustrative comparison at equal visit count, with a new velocity zero point."""
from analysis import *
from scipy.optimize import brentq
from datetime import date,timedelta
def trial(tag,dates,p,q,h,nu,inn):
 t=np.asarray([(date.fromisoformat(s)-date(2000,1,1)).days + 2451545.0-t0 for s in dates])
 v=positions(q,inn,t)[2]
 rows=[]
 def solve(sig,slow=0.,fast=0.):
  C=(sig**2+fast**2)*np.eye(len(v))+slow**2*np.exp(-abs(t[:,None]-t[None,:])/10.)
  W=solve_triangular(cholesky(C,lower=True),np.eye(len(C)),lower=True)*1000.
  z=W@np.ones(len(t))
  def fun(y):
   f=ex.profile(y,None,nu)
   delta=W@(analytic(y,t)[2]-v)
   return np.r_[f,delta-z*((z@delta)/(z@z))]
  sol=least_squares(fun,p,x_scale='jac',ftol=1e-11,xtol=1e-12,max_nfev=120)
  assert sol.success
  return np.linalg.norm(sol.fun)
 th=brentq(lambda sig:solve(sig)-(ndtri(.8)-ndtri(.05)),.2,500)
 for slow,fast in [(0.,0.),(30.,0.),(0.,100.)]:
  for sig in [3.,10.,30.,100.]:
   val=solve(sig,slow,fast)
   rows.append(dict(schedule=tag,sigma=sig,OU10d=slow,white_floor=fast,D=val,power_pct=power(val),white_limit=th))
 return rows,pd.DataFrame(dict(schedule=tag,date=dates,bjd_trial=t+t0,giant_T_kms=v+h[0],frozen_diff_ms=1000*(v+h[0]-analytic(p,t)[2]-b[0])))
if __name__=='__main__':
 ex=Experiment()
 inn=(80,0,0,0,1,0)
 (p,r,mu,b),(q,d,nu,h),_=pairing(ex,inn)
 rows=[]; ledgers=[]
 for n in (1,2,4):
  u=24//n
  dates=[(date(2027+j,7,15)+timedelta(days=round(150*i/(u-1)))).isoformat() for j in range(n) for i in range(u)]
  rec,l=trial(str(n)+' season',dates,p,q,h,nu,inn)
  print(rec[:2]);rows+=rec;ledgers.append(l)
 pd.DataFrame(rows).to_csv(R/'forecast.csv',index=False)
 pd.concat(ledgers).to_csv(R/'dates.csv',index=False)
