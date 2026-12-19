"""Flatten the 56 rows into 560 CCD slots. All slots retained, including SM and absent observations."""
from pathlib import Path
import argparse,csv
from astropy.io import fits
from astropy.time import Time
import numpy as np
from get_gaia import as_rows

def flatten(dest,output):
    raw=as_rows(dest/'nss_flags.csv')
    flags={int(r['transit_id']):[v.strip().lower()=='true' for v in r['al_ccd_used'].strip('()').split(',')]
                     for r in raw if r['solution_type']=='Orbital' and r['al_used']=='true'}
    with fits.open(dest/'epoch.fits') as file:
        t=file[1].data
        used=np.stack(t['used_by_agis_al'])
        nss=np.array([flags.get(tid,[False]*10) for tid in t['transit_id']])
        assert nss.sum()==378 and len(flags)==45 and not np.any(nss & ~used)
        assert not nss[:,0].any()
        idx=np.stack(t['obs_time_tcb'])
        jd=2455197.5+(idx.astype(float)+t['obs_time_bary_corr'][:,None].astype(float))/86400e9
        jd[idx<=0]=np.nan
        tdb=np.full_like(jd,np.nan)
        keep=np.isfinite(jd)
        tdb[keep]=Time(jd[keep],format='jd',scale='tcb').tdb.jd
        assert np.isfinite(tdb[used]).all()
        records=[]
        for i,r in enumerate(t):
            for j in range(10):
                d={'transit_id':int(r['transit_id']), 'ccd':j, 'bjd_tcb':jd[i,j],
                    'bjd_tdb':tdb[i,j], 'agis':int(used[i,j]), 'nss_orbital':int(nss[i,j])}
                for key in ['obs_time_tcb','obs_time_bary_corr','scan_pos_angle','parallax_factor_al',
                            'centroid_pos_al','centroid_pos_error_al','ipd_error_al',
                            'colour_factor_al','agis_source_excess_noise','transit_acq_flags',
                            'transit_proc_flags','ccd_proc_flags','multipeak','blended','gates']:
                    value=r[key]
                    if np.ndim(value)>0: value=value[j]
                    if key in ('transit_acq_flags','transit_proc_flags','ccd_proc_flags'): value=int(value)&65535
                    d[key]=value.item() if hasattr(value,'item') else value
                records.append(d)
        print(f'{len(records)} slots, {nss.sum()} NSS, {used.sum()} AGIS, {len(flags)} NSS transits')
        print('NSS BJD TDB range',tdb[nss].min(),tdb[nss].max())
        with output.open('w',newline='') as fp:
            out=csv.DictWriter(fp,fieldnames=list(records[0]))
            out.writeheader()
            out.writerows(sorted(records,key=lambda d:(d['transit_id'],d['ccd'])))
if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--directory',type=Path,default=Path('data'))
    args.add_argument('--output',type=Path,default=Path('epoch_ccd.csv'))
    a=args.parse_args()
    flatten(a.directory,a.output)
