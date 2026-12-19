"""Reproduce ESA Gaia Archive retrieval for J0008+0128.
python get_gaia.py --directory results_gaia   # fresh acquisition
python get_gaia.py --directory data --local   # verify existing data only
Requires Python >=3.10, requests, numpy, astropy.
"""
from pathlib import Path
import argparse, csv, io, hashlib
from datetime import datetime, timezone
import numpy as np
from astropy.io import fits
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

SOURCE_ID = '2546630699873483008'
TAP = 'https://gea.esac.esa.int/tap-server/tap/sync'
DL = 'https://gea.esac.esa.int/data-server/data'
FIELDS = 'source_id,ra,dec,pmra,pmdec,parallax,phot_g_mean_mag'
def get_queries():
    for label, query in [('gaia_source_dr3', f'select {FIELDS} from gaiadr3.gaia_source where source_id={SOURCE_ID}'),
                     ('gaia_source_dr4', f'select {FIELDS} from gaiadr4.gaia_source where source_id={SOURCE_ID}'),
                     ('nss', f'select * from gaiadr4.nss_two_body_orbit where source_id={SOURCE_ID}')]:
        yield label+'.csv',TAP,dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=query)
    for label,kind,fmt in [('epoch_astrometry','EPOCH_ASTROMETRY','fits'),
                           ('epoch_astrometry','EPOCH_ASTROMETRY','csv'),
                           ('nss_flags','EPOCH_FLAGS_NSS','csv')]:
        yield ('epoch' if fmt=='fits' else label)+'.'+fmt, DL, dict(RETRIEVAL_TYPE=kind, ID=SOURCE_ID, DATA_RELEASE='Gaia DR4',
                                       FORMAT=fmt, DATA_STRUCTURE='DATAMODEL_STANDARD')

def acquire(dest):
    session = requests.Session()
    session.mount('https://',HTTPAdapter(max_retries=Retry(total=3,backoff_factor=2,
        status_forcelist=(429,502,503,504))))
    dest.mkdir(parents=True, exist_ok=True)
    for name,url,params in get_queries():
        target=dest/name
        if target.exists(): raise FileExistsError(target)
        r=session.get(url,params=params,timeout=(30,150))
        r.raise_for_status()
        if name.endswith('.fits'):
            assert r.content.startswith(b'SIMPLE')
        else:
            assert SOURCE_ID.encode('ascii') in r.content and b'source_id' in r.content[:100]
        target.write_bytes(r.content)
        print(datetime.now(timezone.utc).isoformat(),r.url,flush=True)

def as_rows(path):
    with path.open(encoding='utf-8',newline='') as fp:
        return list(csv.DictReader(fp))
def check(dest):
    for name,_,_ in get_queries():
        if not (dest/name).exists(): continue
        print(hashlib.sha256((dest/name).read_bytes()).hexdigest(),name)
        if name.endswith('.csv'):
            records=as_rows(dest/name)
            assert records and all(r['source_id']==SOURCE_ID for r in records)
    d3,d4=[as_rows(dest/f'gaia_source_dr{rel}.csv')[0] for rel in (3,4)]
    # Propagate DR3 (J2016.0) to DR4 (J2017.5) for identity only.
    dx=(float(d4['ra'])-float(d3['ra']))*3.6e6*np.cos(np.deg2rad(float(d3['dec'])))-1.5*float(d3['pmra'])
    dy=(float(d4['dec'])-float(d3['dec']))*3.6e6-1.5*float(d3['pmdec'])
    print('DR3 -> DR4 position difference after propagation (mas)', np.hypot(dx,dy))
    assert np.hypot(dx,dy)<10 and abs(float(d3['phot_g_mean_mag'])-float(d4['phot_g_mean_mag']))<0.1
    rows={int(r['transit_id']):r for r in as_rows(dest/'epoch_astrometry.csv')}
    with fits.open(dest/'epoch.fits') as file:
        t=file[1].data
        assert set(t['transit_id'])==set(rows) and len(t)==len(rows)
        al=np.stack(t['centroid_pos_al'])
        flag=np.stack(t['used_by_agis_al'])
        use=flag[:,1:]
        assert np.isfinite(al[flag]).all()
        print('All FOV rows, AGIS AF CCDs, with >=1 AGIS AF CCD',len(t),use.sum(),use.any(axis=1).sum())
        print('Tangent point (deg)',rows[t['transit_id'][0]]['ra0'],rows[t['transit_id'][0]]['dec0'])
        assert len(t)==56 and use.sum()==398 and use.any(axis=1).sum()==45
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--directory',type=Path,default=Path('results_gaia'))
    parser.add_argument('--local',action='store_true')
    args=parser.parse_args()
    if not args.local:acquire(args.directory)
    check(args.directory)
