"""Generate illustrative background curves at the reported DES best-fit point."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from background import ViscousBackground, effective_w


def main():
    z = np.linspace(0, 2.33, 500)
    m = ViscousBackground(.30921527,70.82626071,-.38870816,.41710642,.06401842,5.99999999,2.33,ngrid=2500)
    lcdm = m.H0*np.sqrt(m.Om0*(1+z)**3+1-m.Om0)
    out = Path('results'); out.mkdir(exist_ok=True)
    for name,y,label,ref in [('density',m.u(z)/m.u(0),r'$\rho_{DE}(z)/\rho_{DE,0}$',np.ones_like(z)),('eos',effective_w(m,z),r'$w_{eff}$',-np.ones_like(z)),('viscosity',m.viscosity(z),r'$8\pi G\eta/H_0$',np.zeros_like(z)),('hubble',m.H(z),r'$H(z)$ [km/s/Mpc]',lcdm)]:
        fig,ax=plt.subplots(); ax.plot(z,y,label='Viscous model'); ax.plot(z,ref,'--',label=r'$\Lambda$CDM (matched $H_0,\Omega_{m0}$)'); ax.set(xlabel='z',ylabel=label); ax.legend(); fig.tight_layout(); fig.savefig(out/f'{name}.pdf'); plt.close(fig)
    np.savetxt(out/'background.csv',np.column_stack([z,m.u(z),effective_w(m,z),m.viscosity(z),m.H(z)]),delimiter=',',header='z,u,w_eff,viscosity,H',comments='')

if __name__=='__main__': main()
