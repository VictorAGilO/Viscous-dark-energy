"""Analytic background solution and derived quantities (flat, radiation-free)."""
import numpy as np
from scipy.integrate import quad
from likelihood_viscous_DESDov import ViscousBackground


def analytical_u(z, Om0, w0, B, A1, p):
    d = 1-1.5*B
    if d <= 0 or p <= 0 or not 0 < Om0 < 1:
        raise ValueError('Invalid parameters')
    c, k = 3*(d+w0)/d, 3*A1/d
    def scalar(z):
        x = 1+z
        if x < 1: raise ValueError('Require z >= 0')
        integral = quad(lambda t: t**(2-p-c)*np.exp(k/p*(t**(-p)-1)), 1, x, epsabs=1e-12, epsrel=1e-12)[0]
        return x**c*np.exp(-k/p*(x**(-p)-1))*(1-Om0+k*Om0*integral)
    return np.vectorize(scalar, otypes=[float])(z)


def effective_w(model, z):
    x = 1+np.asarray(z)
    u = model.u(z)
    return (model.w0 + model.A1/x**model.p + model.A1*model.Om0*x**(3-model.p)/u)/model.d
