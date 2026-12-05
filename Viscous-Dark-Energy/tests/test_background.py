import unittest
import numpy as np
from background import analytical_u, ViscousBackground, effective_w

class BackgroundTests(unittest.TestCase):
    def test_integral(self):
        for pars in [(.30921527,70.82626071,-.38870816,.41710642,.06401842,5.99999999),(.30,70.,-.885,.1166666667,.09653886894,3.1)]:
            om,h,w,b,a,p=pars
            m=ViscousBackground(*pars,2.33,ngrid=2500)
            z=np.linspace(0,2.33,80)
            np.testing.assert_allclose(m.u(z),analytical_u(z,om,w,b,a,p),rtol=2e-7,atol=1e-9)
            self.assertAlmostEqual(float(m.E(0)),1.)
            self.assertTrue(np.all(m.viscosity(z)>=0))
            np.testing.assert_allclose(effective_w(m,z),w-m.E(z)*m.viscosity(z)/m.u(z),atol=2e-7)
    def test_lcdm(self):
        m=ViscousBackground(.3,70,-1,0,0,3,2.33,ngrid=2500)
        z=np.linspace(0,2.33,80)
        np.testing.assert_allclose(m.E(z)**2,.3*(1+z)**3+.7,rtol=1e-8)
        np.testing.assert_allclose(m.u(z),.7)
        np.testing.assert_allclose(effective_w(m,z),-1)

if __name__=='__main__': unittest.main()
