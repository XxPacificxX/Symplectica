# Contributing

Use Python 3.10 or newer and create a virtual environment. The `fast` extra
enables the optional Numba kernels. Install `ias15` when changing the external
reference adapter.

```console
python -m pip install -e ".[dev,fast,validation]"
python -m pytest -q
python -m ruff check .
python -m mypy --strict --follow-imports=silent nbody/validation.py
```

Set `NBODY_DISABLE_JIT=1` before running tests to exercise the NumPy path.
Numerical changes should state the force model, units, initial conditions,
integration horizon, precision, and acceptance limits. Include independent
reference or analytic checks where available. Keep existing result files tied
to their original runs. Save new runs under a separate result name and provide
the command, dependency versions, and measured uncertainty.

Run the experiment for changed scientific claims.

```console
python -m pip install -e ".[dev,fast,validation,ias15]"
python experiments/validate_orbits.py --ias15 --output validation/orbits
```
