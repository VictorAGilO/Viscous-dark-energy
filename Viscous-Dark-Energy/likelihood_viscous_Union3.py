"""Independent viscous dark-energy likelihood: DESI BAO DR2, CC, megamasers.

Requires the same Data/ directory layout as the supplied neutrino likelihood.
No SN or Planck distance priors are included in this first validation run.

Example:
    python likelihood_viscous.py --datasets BAO CC MM --test
    python likelihood_viscous.py --datasets BAO CC MM --mcmc --steps 1000
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp, cumulative_trapezoid
from scipy.interpolate import PchipInterpolator
from scipy.linalg import cho_factor, cho_solve
import pandas as pd

C_LIGHT = 299792.458  # km/s
MASER_V0 = np.array([3319.9, 10192.6, 7801.5, 8525.7, 7172.2, 679.3])
CORE_NAMES = ['Om0', 'H0', 'w0', 'B', 'A1', 'p', 'rd']

class InvalidCosmology(ValueError):
    pass

class ViscousBackground:
    """Separately conserved dust and viscous DE, spatially flat, no radiation."""
    def __init__(self, Om0, H0, w0, B, A1, p, zmax, ngrid=350):
        self.Om0, self.H0, self.w0, self.B, self.A1, self.p = map(
            float, (Om0, H0, w0, B, A1, p))
        self.d = 1.0 - 1.5 * self.B
        if not (0 < self.Om0 < 1 and self.H0 > 0 and self.d > 0 and zmax > 0):
            raise InvalidCosmology('Invalid basic cosmological parameters')
        self.zmax = float(zmax)
        # A dense evaluation grid provides a fast integral interpolator for BAO/MM.
        grid = np.linspace(0.0, self.zmax, int(ngrid))
        def ode(z, y):
            x = 1.0 + z
            u = y[0]
            return [3.0 / (self.d * x) * (
                (self.d + self.w0 + self.A1 / x**self.p) * u
                + self.A1 * self.Om0 * x**(3.0-self.p))]
        sol = solve_ivp(ode, (0., self.zmax), [1.-self.Om0],
                        t_eval=grid, method='DOP853', rtol=2e-9, atol=1e-11)
        if not sol.success or not np.all(np.isfinite(sol.y)):
            raise InvalidCosmology('Integration failed')
        u = sol.y[0]
        x = 1. + grid
        e2 = self.Om0*x**3 + u
        if np.any(u <= 0) or np.any(e2 <= 0):
            raise InvalidCosmology('Nonpositive density or E squared')
        E = np.sqrt(e2)
        du = 3.0 / (self.d*x) * ((self.d+self.w0+self.A1/x**self.p)*u
                                     + self.A1*self.Om0*x**(3.-self.p))
        # 8 pi G eta / H0 = [(1+w0)u - (1+z)u'/3] / E
        viscosity = ((1.+self.w0)*u - x*du/3.) / E
        if np.any(viscosity < -1e-9):
            raise InvalidCosmology('Negative bulk viscosity')
        chi = cumulative_trapezoid(1./E, grid, initial=0.)
        self._E = PchipInterpolator(grid, E)
        self._chi = PchipInterpolator(grid, chi)
        self._u = PchipInterpolator(grid, u)
        self._visc = PchipInterpolator(grid, viscosity)

    def _check(self, z):
        z = np.asarray(z, dtype=float)
        if np.any(~np.isfinite(z)) or np.any(z < 0) or np.any(z > self.zmax):
            raise InvalidCosmology('Redshift outside interpolation range')
        return z

    def E(self, z):
        return self._E(self._check(z))

    def H(self, z):
        return self.H0 * self.E(z)

    def DM(self, z):
        return (C_LIGHT/self.H0) * self._chi(self._check(z))

    def DH(self, z):
        return C_LIGHT/self.H(z)

    def DA(self, z):
        z = self._check(z)
        return self.DM(z)/(1.+z)

    def DL_SN(self, zhd, zhel):
        # Hubble-flow redshift for the comoving distance;
        # heliocentric redshift for the luminosity-distance prefactor.
        return (1.0 + np.asarray(zhel)) * self.DM(zhd)

    def DV(self, z):
        z = self._check(z)
        return (z*self.DM(z)**2*self.DH(z))**(1./3.)

    def u(self, z):
        return self._u(self._check(z))

    def viscosity(self, z):
        return self._visc(self._check(z))


def gaussian_chi2(residual, covariance):
    fac = cho_factor(covariance, lower=True, check_finite=True)
    return float(residual @ cho_solve(fac, residual))

class DataLikelihood:
    def __init__(self, root='.', datasets=('BAO','CC','MM'), zmin=0., zmax=2.33,
                 check_zmax=10., ngrid=350, sn_profile_M=True):
        self.root = Path(root).resolve()
        self.datasets = tuple('DES' if s.upper() in ('DES-DOVEKIE','DESDOV','SN') else s.upper() for s in datasets)
        if not set(self.datasets).issubset({'BAO','CC','MM','DES','UNION3'}):
            raise ValueError('datasets must be BAO, CC, MM, DES and/or UNION3')
        self.zmin, self.zmax = float(zmin), float(zmax)
        self.check_zmax, self.ngrid = float(check_zmax), int(ngrid)
        self.z_needed = 0.
        self.sn_profile_M = bool(sn_profile_M)
        if 'UNION3' in self.datasets:
            # Union3 compressed 23x23 FITS primary image:
            # first row: bin redshifts; first column: observed mu;
            # lower-right 22x22: inverse covariance (precision).
            union_path = self.root/'Data/Union3/mu_mat_union3_cosmo=2_mu.fits'
            if not union_path.exists():
                raise FileNotFoundError(f'Union3 FITS missing: {union_path}')
            from astropy.io import fits
            with fits.open(union_path) as hdul:
                mat = np.asarray(hdul[0].data, dtype=float)
            if mat.shape != (23, 23):
                raise ValueError(f'Unexpected Union3 matrix shape: {mat.shape}')
            z_all, mu_all = mat[0,1:], mat[1:,0]
            precision = mat[1:,1:]
            if not np.allclose(precision, precision.T, rtol=1e-8, atol=1e-8):
                raise ValueError('Union3 precision is not symmetric')
            precision = 0.5*(precision + precision.T)
            cho_factor(precision, lower=True)
            mask = (z_all > self.zmin) & (z_all <= self.zmax)
            if not np.any(mask):
                raise ValueError('No Union3 bins in redshift interval')
            if np.all(mask):
                sub_precision = precision
            else:
                covariance = cho_solve(cho_factor(precision, lower=True), np.eye(len(z_all)))
                sub_cov = covariance[np.ix_(mask,mask)]
                sub_precision = cho_solve(cho_factor(sub_cov, lower=True), np.eye(np.count_nonzero(mask)))
            self.union_z, self.union_mu = z_all[mask], mu_all[mask]
            self.union_prec = sub_precision
            self.union_ones_prec = sub_precision @ np.ones(len(self.union_z))
            self.union_norm = float(np.sum(self.union_ones_prec))
            self.z_needed = max(self.z_needed, float(self.union_z.max()))
        if 'DES' in self.datasets:
            snbase = self.root/'Data/DES-SN5YR/4_DISTANCES_COVMAT'
            datfile = snbase/'DES-Dovekie_HD.csv'
            precfile = snbase/'STAT+SYS.npz'
            if not datfile.exists() or not precfile.exists():
                raise FileNotFoundError(
                    f'DES files missing: {datfile} or {precfile}')
            lines = datfile.read_text().splitlines()
            header = next((i for i, line in enumerate(lines)
                           if line.lstrip().startswith('VARNAMES:')), None)
            if header is None:
                raise ValueError('VARNAMES header missing in DES file')
            cols = lines[header].split(':', 1)[1].split()
            # Read SNANA rows, stripping optional 'SN:' leading token.
            rows = []
            for line in lines[header+1:]:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                tokens = line.split()
                if tokens[0] in ('SN:', 'ROW:'):
                    tokens = tokens[1:]
                if len(tokens) == len(cols):
                    rows.append(tokens)
            if not rows:
                raise ValueError('No DES SN data rows found')
            df = pd.DataFrame(rows, columns=cols)
            for name in ('MU','zHEL','zHD'):
                df[name] = pd.to_numeric(df[name], errors='raise')
            zhd_all = df['zHD'].to_numpy(float)
            zhel_all = df['zHEL'].to_numpy(float)
            mu_all = df['MU'].to_numpy(float)
            with np.load(precfile) as f:
                packed = np.asarray(f['cov'], dtype=float).ravel()
            n = len(zhd_all)
            if len(packed) != n*(n+1)//2:
                raise ValueError(f'DES precision size mismatch: {len(packed)} vs {n*(n+1)//2}')
            precision = np.zeros((n,n), dtype=float)
            ii = np.triu_indices(n)
            precision[ii] = packed
            precision[(ii[1],ii[0])] = packed
            # The supplied array is the inverse covariance (precision).
            # To restrict to a redshift subset, invert first and take the
            # covariance submatrix; slicing precision is NOT equivalent.
            mask = (zhd_all > self.zmin) & (zhd_all <= self.zmax)
            if not np.any(mask):
                raise ValueError('No DES supernovae in selected redshift interval')
            if np.all(mask):
                sub_precision = precision
            else:
                covariance = cho_solve(cho_factor(precision, lower=True), np.eye(n))
                sub_cov = covariance[np.ix_(mask,mask)]
                sub_precision = cho_solve(cho_factor(sub_cov, lower=True),
                                          np.eye(np.count_nonzero(mask)))
            self.sn_z, self.sn_zhel, self.sn_mu = zhd_all[mask], zhel_all[mask], mu_all[mask]
            self.sn_prec = sub_precision
            self.sn_ones_prec = self.sn_prec @ np.ones(len(self.sn_z))
            self.sn_norm = float(np.sum(self.sn_ones_prec))
            self.z_needed = max(self.z_needed, float(self.sn_z.max()))
        if 'CC' in self.datasets:
            cc = np.loadtxt(self.root/'Data/CC/CC_data.dat')
            cov = np.load(self.root/'Data/CC/cov_matCC.npy')
            m = (cc[:,0] > self.zmin) & (cc[:,0] <= self.zmax)
            self.cc_z, self.cc_H = cc[m,0], cc[m,1]
            self.cc_cov = cov[np.ix_(m,m)]
            self.cc_chol = cho_factor(self.cc_cov, lower=True)
            self.z_needed = max(self.z_needed, float(np.max(self.cc_z)))
        if 'BAO' in self.datasets:
            base = self.root/'Data/BAO_data/desi_bao_dr2'
            arr = np.genfromtxt(base/'desi_gaussian_bao_ALL_GCcomb_mean.txt',
                                skip_header=1, dtype=None, encoding=None)
            arr = np.atleast_1d(arr)
            z = np.array([row[0] for row in arr], float)
            obs = np.array([row[1] for row in arr], float)
            qty = np.array([str(row[2]) for row in arr])
            cov = np.loadtxt(base/'desi_gaussian_bao_ALL_GCcomb_cov.txt')
            m = (z > self.zmin) & (z <= self.zmax)
            self.bao_z, self.bao_obs, self.bao_qty = z[m], obs[m], qty[m]
            self.bao_cov = cov[np.ix_(m,m)]
            self.bao_chol = cho_factor(self.bao_cov, lower=True)
            unknown = set(self.bao_qty) - {'DM_over_rs','DH_over_rs','DV_over_rs'}
            if unknown:
                raise ValueError(f'Unknown BAO observables: {unknown}')
            self.z_needed = max(self.z_needed, float(np.max(self.bao_z)))
        if 'MM' in self.datasets:
            mm = np.genfromtxt(self.root/'Data/Megamasers/megamaser.dat')
            mm = np.atleast_2d(mm)
            self.mm_DA, self.mm_eDA = mm[:,1], mm[:,2]
            self.mm_v, self.mm_ev = mm[:,3], mm[:,4]
            if len(self.mm_v) != 6:
                raise ValueError('This MM likelihood expects exactly six megamasers')
            self.mm_evtotal = np.sqrt(self.mm_ev**2 + 250.**2)
            self.z_needed = max(self.z_needed, float((MASER_V0.max()+1000)/C_LIGHT))
        self.model_zmax = max(self.z_needed+0.02, self.check_zmax)
        self.names = (['v1','v2','v3','v4','v5','v6'] if 'MM' in self.datasets else []) + CORE_NAMES
        self.n_data = (len(self.union_z) if 'UNION3' in self.datasets else 0) + (len(self.sn_z) if 'DES' in self.datasets else 0) + (len(self.cc_z) if 'CC' in self.datasets else 0) + (
            len(self.bao_z) if 'BAO' in self.datasets else 0) + (
            12 if 'MM' in self.datasets else 0)

    def unpack(self, theta):
        return dict(zip(self.names, np.asarray(theta, float)))

    def logprior(self, theta):
        if len(theta) != len(self.names) or not np.all(np.isfinite(theta)):
            return -np.inf
        t = self.unpack(theta)
        bounds = {'Om0':(.1,.5), 'H0':(50.,90.), 'w0':(-1.,-1./3.),
                  'B':(0.,2./3.), 'A1':(-.5,.5), 'p':(.5,6.), 'rd':(120.,170.)}
        if not all(lo < t[k] < hi for k,(lo,hi) in bounds.items()):
            return -np.inf
        if 'MM' in self.datasets:
            if not all(abs(t[f'v{i+1}']-MASER_V0[i]) < 1000. for i in range(6)):
                return -np.inf
        return 0.

    def chi2_terms(self, theta):
        if not np.isfinite(self.logprior(theta)):
            raise InvalidCosmology('Outside prior')
        t = self.unpack(theta)
        bg = ViscousBackground(*(t[k] for k in CORE_NAMES[:-1]),
                               zmax=self.model_zmax, ngrid=self.ngrid)
        out = {}
        if 'CC' in self.datasets:
            r = bg.H(self.cc_z)-self.cc_H
            out['CC'] = float(r @ cho_solve(self.cc_chol, r))
        if 'BAO' in self.datasets:
            z = self.bao_z
            DM, DH, DV = bg.DM(z), bg.DH(z), bg.DV(z)
            model = np.empty_like(self.bao_obs)
            for name, values in [('DM_over_rs',DM), ('DH_over_rs',DH),
                                 ('DV_over_rs',DV)]:
                m = self.bao_qty == name
                model[m] = values[m]/t['rd']
            r = self.bao_obs-model
            out['BAO'] = float(r @ cho_solve(self.bao_chol, r))
        if 'MM' in self.datasets:
            vel = np.array([t[f'v{i}'] for i in range(1,7)])
            z = vel/C_LIGHT  # same velocity-redshift approximation as original
            rvel = (vel-self.mm_v)/self.mm_evtotal
            rda = (bg.DA(z)-self.mm_DA)/self.mm_eDA
            out['MM'] = float(rvel@rvel + rda@rda)
        if 'UNION3' in self.datasets:
            # Compressed Union3 bins use their bin redshifts for D_L.
            dL = (1.0 + self.union_z)*bg.DM(self.union_z)
            if np.any(dL <= 0) or not np.all(np.isfinite(dL)):
                raise InvalidCosmology('Invalid Union3 luminosity distance')
            residual = self.union_mu - (5.0*np.log10(dL) + 25.0)
            chi2_raw = float(residual @ self.union_prec @ residual)
            if self.sn_profile_M:
                correction = float(residual @ self.union_ones_prec)
                chi2_raw -= correction**2/self.union_norm
            out['UNION3'] = max(0., chi2_raw) if chi2_raw > -1e-7 else chi2_raw
        if 'DES' in self.datasets:
            dL = bg.DL_SN(self.sn_z, self.sn_zhel)
            if np.any(dL <= 0) or not np.all(np.isfinite(dL)):
                raise InvalidCosmology('Invalid SN luminosity distance')
            mu_model = 5.0*np.log10(dL) + 25.0
            residual = self.sn_mu - mu_model
            chi2_raw = float(residual @ self.sn_prec @ residual)
            if self.sn_profile_M:
                # Profile a free additive magnitude offset analytically.
                # Its fitted value is sum(P r) / sum(P).
                correction = float(residual @ self.sn_ones_prec)
                chi2_sn = chi2_raw - correction**2/self.sn_norm
            else:
                chi2_sn = chi2_raw
            out['DES'] = max(0., chi2_sn) if chi2_sn > -1e-7 else chi2_sn
        return out

    def chi2(self, theta):
        try:
            vals = self.chi2_terms(theta)
            result = sum(vals.values())
            return result if np.isfinite(result) else np.inf
        except (InvalidCosmology, ValueError, FloatingPointError, OverflowError):
            return np.inf

    def logprob(self, theta):
        if not np.isfinite(self.logprior(theta)):
            return -np.inf
        chi2 = self.chi2(theta)
        return -0.5*chi2 if np.isfinite(chi2) else -np.inf


def initial_walkers(like, nwalkers, seed=1234):
    rng = np.random.default_rng(seed)
    base = {'Om0':.30, 'H0':70., 'w0':-.885, 'B':.11666666666666667,
            'A1':.0965388689408379, 'p':3.1, 'rd':147.}
    base.update({f'v{i+1}': MASER_V0[i] for i in range(6)})
    scale = {'Om0':.006, 'H0':.7, 'w0':.008, 'B':.004, 'A1':.004,
             'p':.035, 'rd':.6}
    scale.update({f'v{i+1}':50. for i in range(6)})
    center = np.array([base[k] for k in like.names])
    spread = np.array([scale[k] for k in like.names])
    walkers = []
    tries = 0
    while len(walkers) < nwalkers and tries < 200000:
        tries += 1
        trial = center+rng.normal(size=len(center))*spread
        if np.isfinite(like.logprob(trial)):
            walkers.append(trial)
    if len(walkers) < nwalkers:
        raise RuntimeError('Cannot initialize enough physical walkers; revisit priors')
    return np.array(walkers)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='.', help='directory containing Data/')
    parser.add_argument('--datasets', nargs='+', default=['BAO','CC','MM'])
    parser.add_argument('--zmin', type=float, default=0.)
    parser.add_argument('--zmax', type=float, default=2.33)
    parser.add_argument('--check-zmax', type=float, default=10.)
    parser.add_argument('--ngrid', type=int, default=350)
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--no-profile-M', action='store_true', help='Disable SN magnitude-offset profiling')
    parser.add_argument('--mcmc', action='store_true')
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--walkers', type=int, default=80)
    parser.add_argument('--backend', default='viscous_Union3_BAO_CC_MM.h5')
    args = parser.parse_args()
    like = DataLikelihood(args.root, args.datasets, args.zmin, args.zmax,
                          args.check_zmax, args.ngrid, sn_profile_M=not args.no_profile_M)
    print('Active datasets:', like.datasets)
    print('Parameter order:', like.names)
    print('Number of observations:', like.n_data)
    center = initial_walkers(like, max(args.walkers, 2*len(like.names)+2))[0]
    print('Example physical point chi2 terms:', like.chi2_terms(center))
    if args.test:
        return
    if args.mcmc:
        import emcee
        if args.walkers < 2*len(like.names):
            raise ValueError('Use at least 2*ndim walkers')
        p0 = initial_walkers(like, args.walkers)
        backend = emcee.backends.HDFBackend(args.backend)
        backend.reset(args.walkers, len(like.names))
        sampler = emcee.EnsembleSampler(args.walkers, len(like.names),
                                        like.logprob, backend=backend)
        sampler.run_mcmc(p0, args.steps, progress=True)
        print('Mean acceptance:', np.mean(sampler.acceptance_fraction))
        print('Saved:', args.backend)

if __name__ == '__main__':
    main()
