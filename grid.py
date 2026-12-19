"""Witness grid and matched point. Run with OPENBLAS_NUM_THREADS=1."""
import os
import multiprocessing as mp
import csv
from core import *
ex=Experiment();p0,res0,mu,b0,sol=ex.fit()
def jac(z):
 steps=[.0005,1e-7,1e-6,1e-7,1e-7,1e-7]
 q=[]
 for j,h in enumerate(steps):
  delta=np.zeros_like(z);delta[j]=h
  q.append((ex.profile(z+delta,None,mu)-ex.profile(z-delta,None,mu))/(2*h))
 return np.array(q).T
J=jac(p0)
# Chord iteration, with a Keplerian derivative computed just once.
Jinv=pinv(J)
def run(a):
 family,pin,ph,tilt,az,q,e=a
 inn=(pin,*np.deg2rad([ph,tilt,az]),q,e)
 p=p0.copy()
 best=1e6
 for step in range(7):
  r,mo,b=ex.profile(p,inn,mu,extra=True);dn=np.linalg.norm(r)
  if step==0:
   raw=dn;rawr=np.linalg.norm(r[:31]);rawa=np.linalg.norm(r[31:])
  if dn<best:
   best=dn
   rec=dict(family=family,pin=pin,phase=ph,tilt=tilt,az=az,q=q,ein=e,D_shared=raw,Dr_shared=rawr,Da_shared=rawa,
     D=dn,Dr=np.linalg.norm(r[:31]),Da=np.linalg.norm(r[31:]),power_pct=power(dn),step=step,
     chi_r=sq(res0[:31]+r[:31]),chi_a=sq(res0[31:]+r[31:]),
     **dict(zip(['P','e','w_deg','L_deg','i_deg','O_deg','Mg'],fmt(p))),
     **dict(zip(['gamma','delta','da','dd','mua','mud','parallax'],b)))
  if step>=3 and abs(last-dn)<1e-8:break
  last=dn
  p[:6]-=Jinv@r
 return rec
def getjobs():
 jobs=[]
 for pin in [10,*range(15,31),40,50,60,70,80,90,100,120]:
  for ph in range(0,180,15):jobs.append(('period',pin,ph,0,0,1.,0))
 for t in range(0,181,15):
  for a in range(0,360,45):
   for ph in range(0,180,30):jobs.append(('orientation',80,ph,t,a,1.,0))
 for q,e in [(.8,0),(.6,0),(1,.2),(.8,.2)]:
  for ph in range(0,360,30):
   for a in [0,90,180,270]:jobs.append(('shape',80,ph,0,a,q,e))
 return jobs
if __name__=='__main__':
 assert not agis
 jobs=getjobs()
 print('Grid size',len(jobs),flush=True)
 with mp.Pool(int(os.getenv('NPROC','6'))) as pool,open(R/'grid.csv','w',newline='') as f:
  for k,row in enumerate(pool.imap(run,jobs,chunksize=2)):
   if k==0:w=csv.DictWriter(f,fieldnames=list(row));w.writeheader()
   w.writerow(row)
   if k%50==0:print(k,row['family'],row['pin'],row['tilt'],round(row['D'],4),flush=True);f.flush()
