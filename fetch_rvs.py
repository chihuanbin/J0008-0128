"""Rebuild rvs.csv using local ESA files. With --refresh, redownload first.
Run from any directory. Paths default to the directory containing this script.
ESA/Gaia/DPAC DR4 DataLink products for J0008+0128, obtained 2026-12-17.
https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_spectroscopy/ssec_dm_rvs_epoch_parameters_single.html
"""
import argparse
import csv
import io
from pathlib import Path
import math
import zipfile

from astropy.time import Time

SOURCE = "2546630699873483008"
URL = "https://gea.esac.esa.int/data-server/data"

def fetch(product):
    import requests
    params = dict(RETRIEVAL_TYPE=product, ID="Gaia DR4 " + SOURCE,
                  RELEASE="Gaia DR4", FORMAT="csv", DATA_STRUCTURE="DATAMODEL_STANDARD")
    response = requests.get(URL, params=params, timeout=180)
    response.raise_for_status()
    raw = response.content
    if zipfile.is_zipfile(io.BytesIO(raw)):
        with zipfile.ZipFile(io.BytesIO(raw)) as bundle:
            name, = [s for s in bundle.namelist() if s.lower().endswith(".csv")]
            raw = bundle.read(name)
    if not raw.startswith(b'solution_id,source_id,'):
        raise ValueError("Unexpected ESA payload")
    return raw

def parse(data_dir,refresh=False):
    data_dir.mkdir(parents=True,exist_ok=True)
    def read(name,product):
        path = data_dir / name
        if refresh:
            path.write_bytes(fetch(product))
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        assert rows and all(r["source_id"] == SOURCE for r in rows)
        return rows
    rows = read("rvs_raw.csv","EPOCH_PARAMETERS_RVS_SINGLE")
    flags = read("nss_flags.csv","EPOCH_FLAGS_NSS")
    used = {r["transit_id"] for r in flags if r["solution_type"]=="SB1" and r["rv_used"]=="true"}
    val = [r for r in rows if r["rv_validity_flag"]=="true"
           and all(math.isfinite(float(r[k])) for k in ("obs_time_rv","radial_velocity","radial_velocity_error"))
           and float(r["radial_velocity_error"]) > 0]
    val.sort(key=lambda r: float(r["obs_time_rv"]))
    assert len(val)==len({r["transit_id"] for r in val})==20
    assert used.issubset({r["transit_id"] for r in val}) and len(used)==18
    # Both velocities and epochs are already barycentric. Do not add the ancillary corrections again.
    days = [float(r["obs_time_rv"]) for r in val]
    t = Time([2455197.5]*len(days), days, format="jd", scale="tcb").tdb.jd
    with (data_dir/"rvs.csv").open("w",newline="") as f:
        out=csv.writer(f,lineterminator="\n")
        out.writerow(["bjd","rv_kms","rv_err_kms","transit_id","nss_used"])
        for jd,r in zip(t,val):
            out.writerow([f"{jd:.10f}",r["radial_velocity"],r["radial_velocity_error"],
                          r["transit_id"],int(r["transit_id"] in used)])
    print("Gaia DR4 RVS valid",len(val),"SB1 used",len(used),"epochs in BJD_TDB")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--refresh",action="store_true",help="redownload both raw files from ESA")
    parser.add_argument("--dir",type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    parse(args.dir,args.refresh)
