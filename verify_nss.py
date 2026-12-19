import numpy as np
import pandas as pd
a=pd.read_csv('epoch_ccd.csv')
b=a.loc[a.nss_orbital==1].copy().reset_index(drop=True)
w=1/b.centroid_pos_error_al**2
def avg(col):
 return (w*col).groupby(b.transit_id).sum()/w.groupby(b.transit_id).sum()
obs=avg(b.centroid_pos_al)
t=(b.bjd_tcb-2457936.875)/365.25
phi=np.deg2rad(b.scan_pos_angle)
p=pd.read_csv('data/nss.csv').query('solution_type=="Orbital"').iloc[0]
ra0,dec0=2.005121387405351,1.4827967984967458
east=(p.ra-ra0)*3.6e6*np.cos(np.radians(dec0))+p.pmra*t
north=(p.dec-dec0)*3.6e6+p.pmdec*t
M=2*np.pi*(t*365.25-p.t_periastron)/p.period
E=M.copy()
for x in range(8):E=M+p.eccentricity*np.sin(E)
X=np.cos(E)-p.eccentricity
Y=np.sqrt(1-p.eccentricity**2)*np.sin(E)
i,Om,om=np.deg2rad([p.inclination,p.pos_ascending_node,p.arg_periastron])
A=p.semi_major_axis*(X*np.cos(om)-Y*np.sin(om))
B=p.semi_major_axis*(X*np.sin(om)+Y*np.cos(om))*np.cos(i)
east+=A*np.sin(Om)+B*np.cos(Om)
north+=A*np.cos(Om)-B*np.sin(Om)
calc=avg(east*np.sin(phi)+north*np.cos(phi)+p.parallax*b.parallax_factor_al)
s=np.sqrt(1/w.groupby(b.transit_id).sum())
sig=np.hypot(s,p.astrometric_jitter)
print('N, med σ, RMS resid, chi² nominal, chi² jitter, max abs z')
print(len(calc),s.median(),np.sqrt(np.mean((obs-calc)**2)),np.sum(((obs-calc)/s)**2),np.sum(((obs-calc)/sig)**2),np.max(np.abs((obs-calc)/sig)))
assert len(calc)==45 and abs(np.sum(((obs-calc)/s)**2)-p.obj_func_value)<1e-4

assert len(calc)==45 and abs(float(np.sum(((obs-calc)/s)**2))-p.obj_func_value)<1.e-5
