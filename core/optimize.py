"""Small optimization helpers shared by pygeminal methods."""

from __future__ import annotations


def lbfgs_minimize(fun_grad, x0, gtol=1e-8, ftol=1e-14, maxiter=500, callback=None):
    """Minimize a function with analytic gradient using SciPy L-BFGS-B.

    Args:
        fun_grad: callable x -> (value, grad) with grad of shape x.shape.
        x0: initial point (1D array-like).
        gtol, ftol, maxiter: L-BFGS-B convergence controls.
        callback: optional callback passed to scipy.optimize.minimize.

    Returns:
        scipy OptimizeResult.
    """
    from scipy.optimize import minimize

    return minimize(
        fun_grad,
        x0,
        jac=True,
        method="L-BFGS-B",
        callback=callback,
        options={
            "gtol": gtol,
            "ftol": ftol,
            "maxiter": int(maxiter),
            "maxcor": 20,
            "maxls": 50,
        },
    )
