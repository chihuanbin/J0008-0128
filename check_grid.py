"""Refine the minimum and maximum D in each period and orientation bin."""
from core import *
import pandas as pd
import multiprocessing as mp
ex=Experiment();p,r,mu,b,sol=ex.fit()
def refine(t):
 idx,a=t
 ini=np.r_[a.P,a.e,np.deg2rad([a.w_deg,a.L_deg,a.i_deg,a.O_deg]),a.Mg]
 inn=(a.pin,*np.deg2rad([a.phase,a.tilt,a.az]),a.q,a.ein)
 q,d,nu,h,sol=ex.fit(inn,ini,mu,6)
 return dict(grid_index=idx,family=a.family,pin=a.pin,tilt=a.tilt,D0=a.D,D_fit=np.linalg.norm(d),converged=sol.success,dP=q[0]-a.P)
if __name__=='__main__':
 tab=pd.read_csv(R/'grid.csv')
 ids=[]
 for family,cols in [('period',['pin']),('orientation',['tilt']),('shape',['q','ein'])]:
  a=tab[tab.family==family].groupby(cols).D
  ids+=list(a.idxmin())+list(a.idxmax())
 with mp.Pool(int(os.getenv('NPROC','5'))) as pool:
  result=pd.DataFrame(pool.map(refine,list(tab.loc[ids].iterrows()),chunksize=1))
 print(len(result),result.converged.sum(),max(abs(result.D_fit-result.D0)),max(abs(result.dP)))
 result.to_csv(R/'refine.csv',index=False)
