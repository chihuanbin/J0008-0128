"""Leading quadrupole prediction and a different, noiseless frequency experiment."""
from core import *
import pandas as pd
import multiprocessing as mp
def prediction(p,pin):
 P,e,w,L,i,O,m=p
 M=L-w;E=M
 for _ in range(8):E-=(E-e*np.sin(E)-M)/(1-e*np.cos(E))
 radius=1-e*np.cos(E)
 # beta=(m_a*m_b/M_D^2)*a_in^2/4 in equal-mass case
 return 3./16*(axis(pin,2.)/axis(P,m+2.))**2*(radius**(-3)+(1-e**2)**(-2))
def direct(job):
 pin,e,deg,ph=job
 p=np.array([1200.,e,0.,np.deg2rad(deg),0.,0.,1.7])
 si=init(p,(pin,np.deg2rad(ph),0.,0.,1.,0.))
 z=si.particles
 # Use the relative Jacobi osculating eccentricity vector to construct the
 # nonsingular mean longitude through lambda=theta_true+(M-f).
 N=20
 ts=np.linspace(0,N*1200,128*N+1);angles=[]
 for t in ts:
  si.integrate(float(t))
  x=(z[2].x-.5*(z[0].x+z[1].x));y=(z[2].y-.5*(z[0].y+z[1].y))
  u=(z[2].vx-.5*(z[0].vx+z[1].vx));v=(z[2].vy-.5*(z[0].vy+z[1].vy))
  r=np.hypot(x,y);h=x*v-y*u
  ec=h*h/(r*G*3.7)-1;es=(x*u+y*v)/r*h/(G*3.7)
  ecc=np.hypot(ec,es)
  assert ecc<1
  f=np.arctan2(es,ec);E=np.arctan2(np.sin(f)*np.sqrt(1-ecc**2),np.cos(f)+ecc)
  angles.append(np.arctan2(y,x)+E-ecc*np.sin(E)-f)
 freq=np.polyfit(ts,np.unwrap(angles),1)[0]
 return dict(pin=pin,e=e,M_deg=deg,phase=ph,analytic=prediction(p,pin),measured=freq*1200/tw-1)
def compare():
 p=Experiment().fit()[0]
 g=pd.read_csv(R/'grid.csv');g=g.loc[g.family=='period']
 a=g.groupby('pin').P.agg(['mean','min','max']).reset_index()
 for col in ['mean','min','max']:a[col]-=p[0]
 a['pred']=p[0]*prediction(p,a.pin)
 a['ratio']=a['mean']/a.pred
 a.to_csv(R/'period_shift.csv',index=False)
if __name__=='__main__':
 compare()
 jobs=[(pin,e,M,ph) for pin in (20,40,80) for e in (.05,.15,.25) for M in (0,90,180,270) for ph in range(0,180,15)]
 with mp.Pool(int(os.getenv('NPROC','6'))) as pool:
  d=pd.DataFrame(pool.map(direct,jobs,chunksize=2));d.to_csv(R/'frequency_grid.csv',index=False)
 x=d.groupby(['pin','e','M_deg'])[['measured','analytic']].mean()
 x['relerr']=x.measured/x.analytic-1
 x.to_csv(R/'frequency_summary.csv');print(x.to_string())
