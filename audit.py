"""Selection, projection and data checks for fixed pairs."""
from core import *
import pandas as pd
from scipy.stats import chi2
import json
def from_record(row):
 return np.r_[row['P'],row['e'],np.radians([row[k] for k in ('omega_deg','lambda_deg','i_deg','Omega_deg')]),row['Mgiant']]
def allccd():
 r=pd.read_csv('epoch_ccd.csv')
 r=r[(r.ccd>0)&np.isfinite(r.centroid_pos_al)&np.isfinite(r.scan_pos_angle)&np.isfinite(r.bjd_tdb)&(r.centroid_pos_error_al>0)&np.isfinite(r.parallax_factor_al)].copy()
 def pred(row,inner):
  p=from_record(row)
  t=r.bjd_tdb.values-t0
  if inner:x,y,_=positions(p,(80.,0.,0.,0.,1.,0.),t)
  else:x,y,_=analytic(p,t)
  a=np.radians(r.scan_pos_angle.values)
  tau=(r.bjd_tcb.values-2457936.875)/365.25
  al=(row['dra']+tau*row['pmra'])*np.sin(a)+(row['ddec']+tau*row['pmdec'])*np.cos(a)
  return al+row['parallax']*(x*np.cos(a-p[5])+y*np.sin(a-p[5])+r.parallax_factor_al.values)
 b=json.loads((R/'baseline.json').read_text())
 r['point']=pred(b['point'],False)
 r['triple']=pred(b['match'],True)
 out=[]
 for label,table in [('NSS',r[r.nss_orbital==1]),('AGIS',r[r.agis==1]),('finite',r)]:
  resP=(table.point-table.centroid_pos_al)/table.centroid_pos_error_al;resT=(table.triple-table.centroid_pos_al)/table.centroid_pos_error_al
  Da=np.linalg.norm(resP-resT);dc=np.hypot(Da,b['matched_D']['Dr'])
  out.append(dict(selection=label,Nccd=len(table),Nfov=table.transit_id.nunique(),Da=Da,D=dc,power_pct=power(dc),QaP=sq(resP),QaT=sq(resT),max_abs_zp=max(abs(resP))))
 pd.DataFrame(out).to_csv(R/'selection.csv',index=False)
 r.to_csv(R/'all_ccd_predictions.csv',index=False)
def compression():
 tb=pd.read_csv(R/'rv_predictions.csv')
 d=tb[tb.instrument.str.startswith('LAMOST_MRS')].sort_values(['bjd','instrument'])
 dif=d.rv_kms.values[1::2]-d.rv_kms.values[::2]
 v=d.rv_err_kms.values[1::2]**2+d.rv_err_kms.values[::2]**2
 z=np.average(dif,weights=1/v)
 out=dict(arm_diff=z,err=(1/v).sum()**-.5,arm_score_0=np.sum(dif**2/v),arm_score_1=np.sum((dif-z)**2/v))
 for field in ('point','triple'):
  u=tb.rv_kms-tb[field]
  out[field+'_NOTdiff_z']=(u.iloc[-1]-u.iloc[-2])/np.hypot(*er[-2:])
  pairs=[]
  for day,m in tb.groupby('bjd'):
   pairs.append([int(day),np.mean(m.rv_kms-m[field]),np.sum(m.rv_err_kms**2)/len(m)**2])
  a=pd.DataFrame(pairs,columns=['night','res','var'])
  wt=1/a['var']
  W=wt.groupby(a.night).sum();v=(a.res*wt).groupby(a.night).sum()/W
  out[field+'_nights']=len(v)
  out[field+'_night_chi']=float((W*(v-np.average(v,weights=W))**2).sum())
 out['critical']=chi2.ppf(.95,16)
 (R/'nights.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
 allccd();compression()
