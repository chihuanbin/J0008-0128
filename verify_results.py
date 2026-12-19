"""Read-only numerical cross-check. Run from the project root, Python 3.10+,
NumPy and pandas only. Recomputes ledger statistics, not nonlinear fits or N-body
trajectories. Absolute tolerances are in the units of each output column.
"""
from datetime import date
from pathlib import Path
from statistics import NormalDist
import json
import numpy as np
import pandas as pd

R = Path('results')
def csv(name): return pd.read_csv(R/(name+'.csv'))
def js(name): return json.loads((R/(name+'.json')).read_text())
def near(actual, expected, tol=2e-8):
    np.testing.assert_allclose(actual, expected, atol=tol, rtol=0, equal_nan=False)
def require(ok, label):
    if not ok:
        raise AssertionError(label)
def sq(a): return np.sum(np.asarray(a)**2)
def centered(x, e): return x-np.average(x, weights=e**-2)
def power(d):
    n = NormalDist()
    return np.vectorize(lambda z: 100*n.cdf(z+n.inv_cdf(.05)))(d)
def fields(row, keys): return [row[k] for k in keys.split()]
def complete(tab, n, keys):
    require(len(tab)==n and not tab.duplicated(keys.split()).any(), keys)
    require(np.isfinite(tab.select_dtypes(include='number')).all().all(), keys+' finite')

b = js('baseline')
d, p, t = b['matched_D'], b['point'], b['match']
r, a, v = (csv(x+'_predictions') for x in ['rv','al','rvs'])
for tab, name in [(r,'rv'),(v,'rvs')]:
    raw = pd.read_csv('data/'+name+'.csv')
    pd.testing.assert_frame_equal(raw, tab[raw.columns], check_exact=True)
near([len(r),len(a),len(v),a.n_ccd.sum()],[31,45,20,378])
near([d['Nrv'],d['Nal'],b['q95'],b['q95rv']],[31,45,89.391207873,42.556967804])
for name, row in [('point',p),('triple',t),('triple_directfit',b['fit_to_y_fixed_Mg'])]:
    qr = sq((r[name]-r.rv_kms)/r.rv_err_kms)
    qa = sq((a[name]-a.al)/a.err)
    near([qr,qa,qr+qa], fields(row,'Qrv Qal Qtot'))
for tab, unit, errors, key in [(r,'ms',r.rv_err_kms,'Dr'),(a,'uas',a.err,'Da')]:
    delta = tab.triple-tab.point
    near(1000*delta, tab['diff_'+unit])
    near([np.sqrt(sq(delta/errors)),1000*np.sqrt(np.mean(delta**2)),1000*abs(delta).max()],
         [d[key],b['rms_'+unit],b['max_'+unit]])
near([p['Qtot'],t['Qtot'],np.hypot(d['Dr'],d['Da']),power(d['D'])], fields(d,'QP QT D power'))
near([d['D'],d['initial'],a.err.median()*1000],[.2496283,22.5927054,30.609037],2e-4)
for item, sub in zip(b['rvs'],[v,v[v.nss_used==1]]):
    e = sub.rv_err_kms
    x, y = sub.rv_kms-sub.point_kms, sub.rv_kms-sub.triple_kms
    near([len(sub),np.average(x,weights=e**-2),np.average(y,weights=e**-2),
          sq(centered(x,e)/e),sq(centered(y,e)/e),np.sqrt(sq(centered(x-y,e)/e)),np.sqrt(sq((x-y)/e))],
         fields(item,'N zpP zpT Q_P Q_T D D_fixed'))
print('PASS  RV, transit and Gaia RVS scores, distances and power')

ccd = csv('all_ccd_predictions')
sel = csv('selection').set_index('selection')
nss = ccd[ccd.nss_orbital==1]
for name, tab in [('NSS',nss),('AGIS',ccd[ccd.agis==1]),('finite',ccd)]:
    err = tab.centroid_pos_error_al
    x,y = (tab.point-tab.centroid_pos_al)/err,(tab.triple-tab.centroid_pos_al)/err
    da = np.sqrt(sq(x-y))
    dist = np.hypot(da,d['Dr'])
    near([len(tab),tab.transit_id.nunique(),da,dist,power(dist),sq(x),sq(y),abs(x).max()],
         fields(sel.loc[name],'Nccd Nfov Da D power_pct QaP QaT max_abs_zp'))
near(sel.loc[['NSS','AGIS','finite'],'Nccd'],[378,398,452])
for q in a.itertuples():
    tab = nss[nss.transit_id==q.transit_id]
    w = tab.centroid_pos_error_al**-2
    means = np.average(tab[['centroid_pos_al','point','triple','bjd_tdb','parallax_factor_al']],axis=0,weights=w)
    near([len(tab),w.sum()**-.5,*means],[q.n_ccd,q.err,q.al,q.point,q.triple,q.bjd,q.pf])
n = js('nights')
mrs = r[r.instrument.str.contains('MRS')].sort_values(['bjd','instrument'])
x = np.diff(mrs.rv_kms.to_numpy().reshape(-1,2),axis=1).ravel()
e = np.sqrt((mrs.rv_err_kms.to_numpy().reshape(-1,2)**2).sum(axis=1))
near([np.average(x,weights=e**-2),sum(e**-2)**-.5,sq(x/e),sq(centered(x,e)/e)],
     fields(n,'arm_diff err arm_score_0 arm_score_1'))
for model in ('point','triple'):
    y = r.rv_kms-r[model]
    m = y.groupby(r.bjd).mean()
    g = (r.rv_err_kms**2).groupby(r.bjd)
    weights = g.size()**2/g.sum()
    days = m.index.astype(int)
    wt = weights.groupby(days).sum()
    avg = (weights*m).groupby(days).sum()/wt
    z = np.diff(y[r.instrument=='NOT'])[0]/np.sqrt(sq(r.rv_err_kms[r.instrument=='NOT']))
    near([z,len(wt),sq(centered(avg,wt**-.5)*np.sqrt(wt))],
         [n[model+s] for s in ('_NOTdiff_z','_nights','_night_chi')])
print('PASS  452 CCDs, flags, transit compression, arm contrast and night scores')

g, ref, ab, se = map(csv,['grid','refine','ablation','sensitivity'])
complete(g,1116,'family pin phase tilt az q ein')
complete(ab,20,'pin n_free_outer')
complete(se,13,'scenario')
for tab, key in [(g,'power_pct'),(ab,'power'),(se,'power')]:
    near(np.hypot(tab.Dr,tab.Da),tab.D)
    near(power(tab.D),tab[key])
near(g.D_shared,np.hypot(g.Dr_shared,g.Da_shared))
require((g.D<=g.D_shared+1.e-8).all() and (g.chi_r+g.chi_a<b['q95']).all(),'grid bounds')
require(se.converged.all() and ref.converged.all(),'convergence')
near(g.groupby('family').size().reindex(['period','orientation','shape']),[300,624,192])
near(g.Mg,p['Mgiant'],2e-6)
near(g.loc[ref.grid_index,'D'],ref.D0)
require(len(ref)==84 and abs(ref.D0-ref.D_fit).max()<6.e-5,'grid refinement')
require((ab.pivot(index='pin',columns='n_free_outer',values='D').diff(axis=1).iloc[:,1:]<=1e-7).all().all(),'nested fits')
near(ab[ab.pin==80].sort_values('n_free_outer').D,[d['initial'],1.1100391,.2547548,d['D']],2.e-5)
near(se.set_index('scenario').loc['nominal','D'],d['D'])
f = js('fixed_mass')
near(f['power'],power(f['D']))
for row in [f['point'],f['match'],b['fit_to_y_free_Mg']]:
    near(row['Qtot'],row['Qal']+row['Qrv'])
near([f['point']['Mgiant'],f['match']['Mgiant'],f['D']],[1.67,1.67,.256904],2e-5)
print('PASS  1116 grid points, 84 refinements, 20 controls and 13 sensitivity fits')

num = js('numerical_check')
c, long, base = (num[key] for key in ('comparison','long_integration','reference'))
near(base['D'],d['D'],2e-6)
for row,key in [(p,'p_point'),(t,'p_triple')]:
    near(base[key],[row['P'],row['e'],*np.radians(fields(row,'omega_deg lambda_deg i_deg Omega_deg')),row['Mgiant']],2e-5)
near(fields(c,'n_rv n_ccd n_transits'),[31,378,45])
require(c['observable_vs_DOP853']['weighted_norm']<1.e-6 and
        c['exact_IAS15_vs_DOP853']['weighted_norm']<1.e-6,'integration agreement')
near(long['duration_days'],1000*base['p_triple'][0],1e-5)
require(long['hierarchy_retained_on_sample_grid'] and long['sample_step_d']<=5.01 and
        long['min_outer_pericenter_over_inner_apocenter']>6.8 and long['min_inner_separation_AU']>.45 and
        max(fields(long,'max_abs_rel_energy_drift max_norm_rel_angular_momentum_drift'))<1.e-10,'long integration')
print('PASS  initial elements, integration differences and finite-time checks')

def shift(pin,period,mass,e,M):
    E = M
    for _ in range(30):
        E = M+e*np.sin(E)
    ratio_sq = (2/(2+mass)*(pin/period)**2)**(2/3)
    return 3/16*ratio_sq*((1-e*np.cos(E))**-3+(1-e**2)**-2)
sh = csv('period_shift').set_index('pin').sort_index()
j = g[g.family=='period'].groupby('pin')
near(j.size(),12)
near(j.P.agg(['mean','min','max'])-p['P'],sh[['mean','min','max']])
near(sh.pred,p['P']*shift(sh.index,p['P'],p['Mgiant'],p['e'],np.deg2rad(p['lambda_deg']-p['omega_deg'])))
near(sh.ratio,sh['mean']/sh.pred)
u = csv('frequency_grid')
complete(u,432,'pin e M_deg phase')
near(shift(u.pin,1200.,1.7,u.e,np.deg2rad(u.M_deg)),u.analytic,1.e-11)
cols = ['pin','e','M_deg']
s = csv('frequency_summary').set_index(cols).sort_index()
near(u.groupby(cols).size(),12)
near(u.groupby(cols)[['measured','analytic']].mean(),s[['measured','analytic']])
near(s.relerr,s.measured/s.analytic-1)
require(len(s)==36 and abs(s.relerr).max()<.033,'phase-mean grid')
print('PASS  period shifts, 432 trajectories and 36 phase-averaged frequencies')

fc, dates = csv('forecast'),csv('dates')
complete(fc,36,'schedule sigma OU10d white_floor')
complete(dates,72,'schedule date')
near(power(fc.D),fc.power_pct)
near(dates.bjd_trial,[2451545+(date.fromisoformat(x)-date(2000,1,1)).days for x in dates.date])
for k,limit in zip([1,2,4],[9.8518244,8.6298165,9.9415303]):
    label = f'{k} season'
    sub = fc[fc.schedule==label]
    times = dates[dates.schedule==label]
    near(times.groupby(times.date.str[:4]).size(),[24//k]*k)
    near(sub.white_limit,limit,2e-3)
    require((sub.sort_values('sigma').groupby(['OU10d','white_floor']).D.diff().dropna()<0).all(),'noise monotonicity')
    white = sub[(sub.OU10d==0)&(sub.white_floor==0)]
    require(((white.sigma<limit)==(white.power_pct>80)).all(),'white-noise power crossing')
print('PASS  72 trial dates and 36 forecast distances, power and thresholds')
