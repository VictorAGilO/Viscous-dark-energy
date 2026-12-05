# Viscous Dark Energy

Research code accompanying *A redshift-dependent bulk-viscosity model for dynamical dark energy: background evolution and observational constraints*.

## Installation

Python 3.10+ recommended. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python plot_background.py
```

The background example requires no observational data. It compares the reported DES best-fit background with a flat LambdaCDM background at matched H0 and matter density (not an independently fitted LambdaCDM model). Outputs are in `results/`. The analytic integral is checked against the original DOP853 implementation.

## Observational likelihoods

The original DES-Dovekie and Union3 likelihood implementations are retained. Obtain the exact data releases and arrange them as specified in `Data/README.md`. Run from the repository root:

```bash
python likelihood_viscous_DESDov.py --datasets DES BAO CC MM --test
python likelihood_viscous_Union3.py --datasets UNION3 BAO CC MM --test
python likelihood_viscous_DESDov.py --datasets DES BAO CC MM --mcmc --walkers 80 --steps 100 --backend smoke_DES.h5
```

The last command is a smoke test, not a converged inference. The CLI resets the named backend: use a new filename to avoid overwriting existing chains. Verify numerical settings (grid resolution, redshift checks and priors) against the original production notebook before attempting to reproduce published chains. The supplied CLI defaults are inherited from the original code and are not certified production settings.

## Status and limitations

Background tests and plotting were executed successfully. Full likelihood and MCMC runs have not been validated in this package: the original DES, BAO, CC and maser data are missing, and emcee was unavailable in the test environment. Pantheon+ likelihood, original chains, independently fitted reference-model likelihoods and exact publication figures are not included. The convergence notebook is retained as a historical audit; adapt its local paths before running it. This is a preliminary research-code release, not yet a complete reproduction archive.

No third-party data are redistributed. Confirm authorship, licensing and citation details before public release.
