"""Forward model for J0008+0128. Run with work/ as current directory."""
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.time import Time
from scipy.optimize import least_squares
from scipy.linalg import cholesky,solve_triangular
from scipy.special import ndtr,ndtri
import rebound
import csv,os
with open("data/nss_flags.csv") as h:
 flags=list(csv.DictReader(h))
mask={int(r['transit_id']):[v.strip()=='true' for v in r['al_ccd_used'].strip('()').split(',')] for r in flags if r['solution_type']=='Orbital' and r['al_used']=='true'}
agis=os.environ.get("USE_AGIS")=="1"
D=Path('data'); R=Path('results'); R.mkdir(exist_ok=True)
rv=np.genfromtxt(D/'rv.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
t0=rv['bjd'][0]; tr=rv['bjd']-t0
yr,er=rv['rv_kms'],rv['rv_err_kms']
arm=0.5*((rv['instrument']=='LAMOST_MRS_r').astype(float)-(rv['instrument']=='LAMOST_MRS_b').astype(float))
with fits.open(D/'epoch.fits') as h:
 d=h[1].data
 F=lambda n:np.stack(d[n])
 agismask=F('used_by_agis_al')
 nssmask=np.array([mask.get(int(t),[False]*10) for t in d['transit_id']])
 ti,j=np.where((agismask if agis else nssmask) & (np.arange(10)>0) & np.isfinite(F('centroid_pos_al')) & (F('centroid_pos_error_al')>0)&np.isfinite(F('scan_pos_angle')))
 get=lambda n:F(n)[ti,j].astype(float)
 tc=2455197.5+(get('obs_time_tcb')+d['obs_time_bary_corr'][ti].astype(float))/8.64e13
 ta=Time(tc,format='jd',scale='tcb').tdb.jd-t0
 theta=np.deg2rad(get('scan_pos_angle')); pf=d['parallax_factor_al'][ti].astype(float)
 ya,ea,ipd=get('centroid_pos_al'),get('centroid_pos_error_al'),get('ipd_error_al')
 transit=d['transit_id'][ti].astype('int64')
assert len(ta)==(398 if agis else 378) and len(np.unique(ti))==45
tau=(tc-2457936.875)/365.25
s,c=np.sin(theta),np.cos(theta)
X=np.column_stack((s,c,s*tau,c*tau))
Z=np.column_stack((np.ones(len(tr)),arm))
def pinv(A):return np.linalg.pinv(A,rcond=1e-12)
def projector(A):return np.eye(len(A))-A@pinv(A)
G=0.00029591220828559104
kms=149597870.7/86400
tw=2*np.pi
md=2.
def axis(P,mt):return (G*mt*(P/tw)**2)**(1/3)
def mg_for_k(P,e,K,i,mass=md):
 f=(K/kms)**3*(1-e**2)**1.5*P/(tw*G)
 return (mass**3*np.sin(i)**3/f)**.5-mass
i0,w0,node0=np.deg2rad([93.91,35.4,71.46])
seed=np.array([1217.15,.0853,w0,w0+tw*(t0-2456753.7)/1217.15,i0,node0,mg_for_k(1217.15,.0853,16.66,i0)])
def analytic(p,t,dm=md):
 P,e,w,l,i,O,m=p; M=l-w+tw*t/P; E=M.copy()
 for _ in range(6): E-=(E-e*np.sin(E)-M)/(1-e*np.cos(E))
 a=axis(P,m+dm)*dm/(m+dm); h=(1-e**2)**.5
 x=a*(np.cos(E)-e);y=a*h*np.sin(E)
 X=x*np.cos(w)-y*np.sin(w);Y=x*np.sin(w)+y*np.cos(w)
 v=a*(tw/P)*(-np.sin(E)*np.sin(w)+h*np.cos(E)*np.cos(w))/(1-e*np.cos(E))
 return X,Y*np.cos(i),v*np.sin(i)*kms
def init(p,inn,dm=md):
 P,e,w,l,i,O,m=p
 pin,ph,tilt,az,q,ein=inn
 sim=rebound.Simulation();sim.G=G;sim.integrator='ias15'
 # Rotate inner plane by azimuth about the outer normal, tilt about local x',
 # then rotate both by inclination i about the common x axis.
 ma=dm/(1+q);mb=dm-ma
 sim.add(m=ma)
 sim.add(m=mb,P=pin,e=ein,M=ph,inc=tilt,Omega=az,omega=0.)
 sim.add(m=m,P=P,e=e,M=l-w,omega=w,inc=0.,Omega=0.)
 sim.move_to_com()
 return sim
def positions(p,inn,t,dm=md):
 sim=init(p,inn,dm); part=sim.particles[2];i=p[4]
 order=np.argsort(t); out=np.empty((3,len(t)))
 for a in order:
  sim.integrate(float(t[a]))
  out[0,a]=part.x
  out[2,a]=part.vy*np.sin(i)*kms+part.vz*np.cos(i)*kms
  out[1,a]=part.y*np.cos(i)-part.z*np.sin(i)
 return out
# One integration per transit, linearly propagated to each CCD by the exact
# instantaneous velocity. RV rows are evaluated at their own times.
groups,first,tid=np.unique(ti,return_index=True,return_inverse=True)
tgrid=np.r_[tr,ta[first]]
tsort=np.argsort(tgrid)
dt=ta-ta[first][tid]
def observable(p,inn=None,dm=md):
 i,O=p[4:6]
 if inn is None:
  xx,yy,v=analytic(p,np.r_[tr,ta],dm);x=xx[len(tr):];y=yy[len(tr):];v=v[:len(tr)]
 else:
  sim=init(p,inn,dm); b=sim.particles[2]
  x,y,dx,dy=np.empty((4,len(groups)));v=np.empty(len(tr));ci,si=np.cos(i),np.sin(i)
  for k in tsort:
   sim.integrate(float(tgrid[k]))
   if k<len(tr):v[k]=kms*(b.vy*si+b.vz*ci)
   else:
    l=k-len(tr);x[l]=b.x;y[l]=b.y*ci-b.z*si;dx[l]=b.vx;dy[l]=b.vy*ci-b.vz*si
  x=x[tid]+dt*dx[tid];y=y[tid]+dt*dy[tid]
 return v,x*np.cos(theta-O)+y*np.sin(theta-O)
class Experiment:
 def __init__(self,rho=0.,jitter=0.,use_rv=None,contrast=True,binning=True,al_jitter=0.):
  self.sel=np.arange(len(tr)) if use_rv is None else np.flatnonzero(use_rv)
  self.er=np.hypot(er[self.sel],jitter);self.n=len(self.sel)
  self.Z=Z[self.sel,:2 if contrast else 1];self.zw=self.Z/self.er[:,None]
  self.projZ=pinv(self.zw)
  cal=np.sqrt(np.maximum(ea**2-ipd**2,0.))
  C=np.diag(ea**2-rho*cal**2)+rho*np.outer(cal,cal)*(ti[:,None]==ti[None,:])
  if binning:
   A=(groups[:,None]==ti[None,:]).astype(float)/ea[None,:]**2
   A/=A.sum(axis=1)[:,None]
   self.A=A;self.sig=np.sqrt(np.diag(A@C@A.T)+al_jitter**2)
   self.W=A/self.sig[:,None]
  else:
   self.W=solve_triangular(cholesky(C,lower=True),np.eye(len(C)),lower=True)
  self.Xw=self.W@X
 def profile(self,p,inn=None,target=None,dm=md,extra=False):
  v,o=observable(p,inn,dm)
  r,a=(yr,ya) if target is None else target
  beta=self.projZ@((r-v)[self.sel]/self.er)
  modelr=v+Z[:,:len(beta)]@beta
  H=np.column_stack((self.Xw,self.W@(pf+o)))
  b=pinv(H)@(self.W@a); modela=X@b[:4]+b[4]*(pf+o)
  resid=np.r_[((modelr-r)[self.sel]/self.er),self.W@(modela-a)]
  if extra:return resid,(modelr,modela),np.r_[beta,b]
  return resid
 def fit(self,inn=None,x=seed,target=None,free=7,dm=md,maxeval=35):
  def fun(z):return self.profile(np.r_[z,x[free:]],inn,target,dm)
  sol=least_squares(fun,x[:free],x_scale='jac',ftol=1e-9,gtol=1e-8,xtol=1e-11,max_nfev=maxeval,diff_step=3e-7)
  p=np.r_[sol.x,x[free:]]
  res,model,b=self.profile(p,inn,target,dm,True)
  return p,res,model,b,sol
def sq(r):return r@r
def fmt(p):return np.r_[p[:2],np.rad2deg(p[2:6]),p[6]]
def power(d):return 100*ndtr(ndtri(.05)+d)
