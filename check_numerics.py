"""Independent observer-frame integration and finite-time audit of the 80-d case.

Run from the directory containing core.py and data/, e.g.
OPENBLAS_NUM_THREADS=1 python3 check_numerics.py results/numerical_check.json
Optional argument: output JSON path. The default is beside this script.
The dynamical checks apply to the stated Newtonian witness only.
"""
from pathlib import Path
import json
import sys
import numpy as np
import scipy
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
import core as C

INN = (80., 0., 0., 0., 1., 0.)
# Independent unit constants. The solar mass convention is shared with core.
G = 0.00029591220828559104
AU_DAY_TO_KMS = 149597870.7 / 86400.


def rot_x(i):
    return np.array([[1., 0., 0.], [0., np.cos(i), -np.sin(i)], [0., np.sin(i), np.cos(i)]])


def rot_z(w):
    return np.array([[np.cos(w), -np.sin(w), 0.], [np.sin(w), np.cos(w), 0.], [0., 0., 1.]])


def kepler_jacobi(period, ecc, mean, total_mass, to_sky):
    """Relative position and velocity from a scalar Kepler root, no REBOUND."""
    n = 2*np.pi / period
    a = np.cbrt(G*total_mass/n**2)
    E = brentq(lambda u: u - ecc*np.sin(u) - mean, mean - 1., mean + 1.,
               xtol=1.e-15, rtol=1.e-15)
    h = np.sqrt(1.-ecc**2)
    r = a*np.array([np.cos(E)-ecc, h*np.sin(E), 0.])
    v = n*a*np.array([-np.sin(E), h*np.cos(E), 0.])/(1.-ecc*np.cos(E))
    return np.vstack((to_sky@r, to_sky@v))


def independent_initial(pp):
    """Observer frame; z increases away from us, AL = x cos(theta) + y sin(theta)."""
    P, e, w, longitude, i, O, mg = pp
    m = np.array([1., 1., mg])
    mass12 = m[0]+m[1]
    R = rot_z(O)@rot_x(i)
    rel_in = kepler_jacobi(80., 0., 0., mass12, R)
    rel_out = kepler_jacobi(P, e, longitude-w, m.sum(), R@rot_z(w))
    cm12 = -m[2]/m.sum()*rel_out
    state = np.stack((cm12-m[1]/mass12*rel_in, cm12+m[0]/mass12*rel_in,
                      mass12/m.sum()*rel_out), axis=1)
    return m, state, R


def rhs(t, y, masses):
    pos, vel = y.reshape(2, 3, 3)
    acc = np.zeros_like(pos)
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        dr = pos[b]-pos[a]
        f = (G/(dr@dr)**1.5)*dr
        acc[a] += masses[b]*f
        acc[b] -= masses[a]*f
    return np.concatenate((vel.ravel(), acc.ravel()))


def compare(pp, b, ex):
    m, start, R = independent_initial(pp)
    sim = C.init(pp, INN)
    ref = np.empty((3, 6))
    sim.serialize_particle_data(xyzvxvyvz=ref)
    delta = np.stack((ref[:, :3]@R.T, ref[:, 3:]@R.T)) - start
    times = np.r_[C.tr, C.ta]
    grid, inverse = np.unique(times, return_inverse=True)
    solution = solve_ivp(rhs, (0., grid.max()), start.ravel(), args=(m,), method='DOP853',
                         t_eval=grid, max_step=2., rtol=2.5e-14, atol=2.e-16)
    if not solution.success:
        raise RuntimeError(solution.message)
    n = len(C.tr)
    states = solution.y[:, inverse].reshape(2, 3, 3, -1)
    rv = states[1, 2, 2, :n]*AU_DAY_TO_KMS
    al = states[0, 2, 0, n:]*np.cos(C.theta)+states[0, 2, 1, n:]*np.sin(C.theta)
    # C.positions integrates IAS15 at each individual CCD epoch, unlike C.observable.
    x, y, v = C.positions(pp, INN, times)
    exact_al = x[n:]*np.cos(C.theta-pp[5])+y[n:]*np.sin(C.theta-pp[5])
    obs_v, obs_al = C.observable(pp, INN)
    def summary(vv, aa):
        dv = (vv-rv)*1.e3
        da = (aa-al)*b[-1]*1.e3
        return dict(max_abs_rv_m_s=np.max(abs(dv)), max_abs_AL_AU=np.max(abs(aa-al)),
                    max_abs_AL_microas=np.max(abs(da)), rms_rv_m_s=np.sqrt(np.mean(dv**2)),
                    rms_AL_microas=np.sqrt(np.mean(da**2)),
                    weighted_norm=np.linalg.norm(np.r_[dv/(1.e3*C.er), ex.W@(da/1.e3)]),
                    unbinned_weighted_norm=np.linalg.norm(np.r_[dv/(1.e3*C.er), da/(1.e3*C.ea)]))
    return dict(n_rv=n, n_ccd=len(C.ta), n_transits=len(np.unique(C.ti)),
                max_CCD_delay_d=np.max(abs(C.dt)), baseline_d=grid.max(),
                DOP853=dict(rtol=2.5e-14, atol=2.e-16, max_step_d=2., nfev=solution.nfev),
                observer_frame_t0=dict(order='mass1, mass2, giant (z positive for recession)',
                                       positions_AU=start[0].tolist(), velocities_AU_d=start[1].tolist()),
                initial_max_abs_position_AU=np.max(abs(delta[0])),
                initial_max_abs_velocity_AU_d=np.max(abs(delta[1])),
                exact_IAS15_vs_DOP853=summary(v[:n], exact_al),
                observable_vs_DOP853=summary(obs_v, obs_al),
                max_abs_observable_minus_exact_IAS15_AL_microas=np.max(abs(obs_al-exact_al))*b[-1]*1.e3)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def jacobi(r, v, mass):
    """Osculating semimajor axis and eccentricity for a Jacobi relative state."""
    mu = G*mass
    a = 1./(2./norm(r)-np.sum(v*v, axis=1)/mu)
    evec = np.cross(v, np.cross(r, v))/mu-r/norm(r)[:, None]
    return a, norm(evec)


def long_run(pp):
    sim = C.init(pp, INN)
    assert str(sim.integrator).lower() == 'ias15'
    eps = float(sim.integrator.epsilon)
    duration = 1000*pp[0]
    times = np.linspace(0., duration, int(np.ceil(duration/(INN[0]/16)))+1)
    states = np.empty((len(times), 3, 6))
    for k, t in enumerate(times):
        if k:
            sim.integrate(float(t))
        sim.serialize_particle_data(xyzvxvyvz=states[k])
    assert np.all(np.isfinite(states))
    m = np.array([1., 1., pp[-1]])
    mass12 = m[0]+m[1]
    pos, vel = states[:, :, :3], states[:, :, 3:]
    # Barycentric energy and total angular momentum, calculated independently.
    energy = .5*np.sum(m[None, :, None]*vel**2, axis=(1, 2))
    L = np.sum(m[None, :, None]*np.cross(pos, vel), axis=1)
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        energy -= G*m[a]*m[b]/norm(pos[:, a]-pos[:, b])
    dE = abs(energy/energy[0]-1.)
    dL = norm(L-L[0])/norm(L[0])
    inner = states[:, 1]-states[:, 0]
    outer = states[:, 2]-(m[0]*states[:, 0]+m[1]*states[:, 1])/mass12
    ai, ei = jacobi(inner[:, :3], inner[:, 3:], mass12)
    ao, eo = jacobi(outer[:, :3], outer[:, 3:], m.sum())
    assert np.min(ai)>0 and np.min(ao)>0 and np.max(ei)<1 and np.max(eo)<1
    margin = ao*(1.-eo)/(ai*(1.+ei))
    return dict(integrator='IAS15', epsilon=eps, initial_outer_periods=1000,
                duration_days=duration, duration_Julian_yr=duration/365.25,
                n_samples=len(times), sample_step_d=times[1],
                max_abs_rel_energy_drift=dE.max(), final_abs_rel_energy_drift=dE[-1],
                max_norm_rel_angular_momentum_drift=dL.max(), final_norm_rel_angular_momentum_drift=dL[-1],
                min_inner_separation_AU=norm(inner[:, :3]).min(),
                min_outer_COM_separation_AU=norm(outer[:, :3]).min(),
                min_giant_to_component_AU=min(norm(pos[:, 2]-pos[:, j]).min() for j in (0, 1)),
                inner_a_range_AU=[ai.min(), ai.max()], outer_a_range_AU=[ao.min(), ao.max()],
                max_inner_e=ei.max(), max_outer_e=eo.max(),
                min_outer_pericenter_over_inner_apocenter=margin.min(),
                hierarchy_retained_on_sample_grid=bool(margin.min()>1.),
                note='Extrema refer to the output grid. Finite-time Newtonian check only.')


def main():
    if C.agis or len(C.ta)!=378 or len(C.tr)!=31 or C.md != 2.:
        raise ValueError('Use the nominal NSS selection with 31 RVs, 378 CCDs and 2 solar masses.')
    ex = C.Experiment(binning=True)
    assert ex.W.shape==(45, 378)
    p, r, mu, b, sol = ex.fit()
    pp, diff, pred, bb, sol2 = ex.fit(INN, p, mu, 6)
    assert sol.success and sol2.success
    out = dict(versions=dict(numpy=np.__version__, scipy=scipy.__version__, rebound=C.rebound.__version__),
               reference=dict(t0_BJD=float(C.t0), inner=INN, p_units='days, e, rad, rad, rad, rad, solar mass',
                               p_point=p.tolist(), p_triple=pp.tolist(), triple_parallax_mas=bb[-1],
                               weights='Independent formal errors with 45 transit means',
                               triple_linear_parameters=bb.tolist(), point_linear_parameters=b.tolist(),
                               D=np.linalg.norm(diff)),
               comparison=compare(pp, bb, ex), long_integration=long_run(pp))
    assert out['comparison']['observable_vs_DOP853']['weighted_norm'] < 1.e-5
    assert out['long_integration']['hierarchy_retained_on_sample_grid']
    file = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('numerical_check.json')
    rendered = json.dumps(out, indent=2, allow_nan=False)+'\n'
    file.write_text(rendered, encoding='utf-8')
    print(rendered)


if __name__=='__main__':
    main()
