# Orbital discrimination in J0008+0128

Reproducibility material for Chi & Wang, 17 December 2026. The model is Newtonian, with a dark inner subsystem. The main experiment is the fixed 31 + 45 design. All required inputs are present. Nothing needs to be fetched to run the science scripts.

## Run

Use Python 3.12 in a clean virtual environment. Run from the top level of this extracted archive. The full run regenerates tables and figures in the working copy. Keep an untouched copy for comparisons.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 verify_results.py
NPROC=5 bash reproduce.sh > replay.log 2>&1
tail -n 6 replay.log
```

The quick check uses NumPy and pandas and recomputes the reported statistics from saved ledgers. The full computation, including two integrators, uses the versions recorded in requirements.txt. To run serially set NPROC=1. Tiny optimizer and integration differences can depend on hardware and numerical libraries. The checks use numerical tolerances. A successful run ends with six PASS lines.  

## Input provenance

- The ground series in data/rv.csv is the local transcription of Table S1 of Zhao et al. (2026), [Science Advances, 12, eaeg3307](https://doi.org/10.1126/sciadv.aeg3307), distributed with the authors' earlier J0008 analysis. All 31 BJD, velocity, error and S/N tuples were checked in order against [the authors' supplementary table](https://arxiv.org/pdf/2611.14998), page S16. We use the printed precision and errors. We do not use an alternative velocity weighting from the earlier analysis code.
- ESA/Gaia/DPAC, DR4. Source 2546630699873483008. Obtained 2026-12-17. TAP gaia_source for DR3 and DR4 and DR4 nss_two_body_orbit identify the source and catalogue validation target. DataLink EPOCH_ASTROMETRY is included as epoch.fits and epoch_astrometry.csv. The separate EPOCH_FLAGS_NSS is nss_flags.csv. The FITS export omits some constant columns, including the tangent point. Its value comes from the CSV export. FITS and CSV join on the full 64-bit transit identifier. Never open the source identifiers as floating-point numbers.
- data/rvs_raw.csv holds the EPOCH_PARAMETERS_RVS_SINGLE product, with 20 valid transits. The Gaia epoch radial velocities form a separate check. data/fetch_rvs.py converts the already barycentric TCB dates to TDB once and records the SB1 flag. data/rvs.csv contains the derived TDB times. Ground-based BJDs are assumed to be TDB. No astrometric catalogue objective is added to the epoch fit.
- See the [DR4 data model](https://gea.esac.esa.int/archive/documentation/GDR4/), especially sections 25.3.1, 25.10.3, 25.18.2 and [NSS preprocessing](https://gea.esac.esa.int/archive/documentation/GDR4/Data_analysis/chap_cu4nss/sec_cu4nss_intro/ssec_cu4nss_intro_preprocessing.html). The known missing flags for supplementary solutions do not enter this main-table Orbital solution. The Gaia data and ground measurements remain subject to their respective provenance and citation requirements.

Optional public re-acquisition into a new directory, with the data already saved in this package left intact, uses

```bash
python3 get_gaia.py --directory new_esa_data
python3 data/fetch_rvs.py --refresh --dir new_rvs
```

## Analysis map

| Files | Role |
|---|---|
| get_gaia.py, make_flat.py, verify_nss.py | Verify the source, expand the transit masks, reproduce the catalogue objective 35.35199673. |
| core.py | Kepler and Jacobi dynamics, scan projection, covariance and linear profiling. |
| analysis.py, mass.py | Match a triple to the common point orbit, fit the measured data separately, vary masses and errors, calculate ablations. |
| audit.py | Frozen predictions for all available CCDs, red/blue pairing and 17-night compression. |
| grid.py, check_grid.py | 300 period-phase, 624 orientation and 192 shape evaluations. Nonlinear refinement of 84 extrema. |
| clock.py | Quadrupole prediction and 432 separate, noiseless checks of the outer longitude rate. |
| forecast.py | 24 idealized future visits per design. These dates are simulated and are not an observing commitment. |
| check_numerics.py | Independent Cartesian DOP853 trajectory and a finite-time IAS15 check of the reference orbit. |
| plot.py, verify_results.py | Vector figures and read-only ledger checks. |

## Conventions and limits

Units are days, solar masses, au, km/s and mas. Angular columns labelled deg and the phase/tilt/az columns in grid.csv use degrees. The numerical_check.json element vectors use radians in the order P, e, omega, lambda0, i, Omega, Mgiant. Inner tuples use P, mean anomaly, tilt, azimuth, mass ratio, eccentricity. Positive line-of-sight velocities are receding. At the first Table S1 epoch a zero-phase circular reference points along the outer node. The reference dark mass is fixed at two solar masses.

The primary matched pair is stored in results/baseline.json. Its vectors minimize different objectives. The point orbit is fitted to observations. The triple is matched to the point predictions. Direct fits to the observations are also saved. The grid uses a common Keplerian Jacobian, so its phase-zero row differs slightly from the full nonlinear solution. The exact 80-day separation is 0.2496283. For Table 2, results/ablation.csv changes only the allowed outer elements and profiles seven linear nuisance parameters throughout.

Power values in these tables are ceilings in percent, not posterior probabilities. A small separation does not imply that either model has a good absolute fit. The data-dependent selection of Gaia observations, intranight noise and systematic calibration are not fully specified by the formal Gaussian model. The tested grids are neither a population sample nor a continuous exclusion curve. Long integration is for the specified coplanar orbit only. No formation prior, white-dwarf cooling likelihood or inference on neutron-star radii is included.


