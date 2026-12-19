"""Small, testable statistical helpers for cosmology plots."""
from __future__ import annotations

import numpy as np


def jackknife_covariance(samples: np.ndarray, *, min_valid_fraction: float = 1.0):
    """Estimate covariance from delete-one jackknife realizations.

    Parameters
    ----------
    samples
        Shape (n_jackknife, n_bins). Every row is one delete-one estimate.
    min_valid_fraction
        Fraction of jackknife realizations required for a column to be retained.
        The default requires every realization, which avoids pairwise covariance
        estimates that may not be positive semi-definite.

    Returns
    -------
    covariance, standard_error, valid_bins
        Covariance has shape (n_bins, n_bins); invalid columns/rows are NaN.
        The jackknife covariance is (N-1)/N * sum((x_i - mean)(x_i - mean)^T).
    """
    values = np.asarray(samples, dtype=float)
    if values.ndim != 2:
        raise ValueError("samples must be a 2-D (n_jackknife, n_bins) array")
    n_jack, n_bins = values.shape
    if n_jack < 2:
        raise ValueError("at least two jackknife realizations are required")
    if not (0.0 < min_valid_fraction <= 1.0):
        raise ValueError("min_valid_fraction must be in (0, 1]")

    finite = np.isfinite(values)
    required = int(np.ceil(min_valid_fraction * n_jack))
    valid_bins = finite.sum(axis=0) >= required
    covariance = np.full((n_bins, n_bins), np.nan, dtype=float)
    valid_indices = np.flatnonzero(valid_bins)
    if valid_indices.size:
        # Use a common complete set of rows for the retained bins. With the
        # default required=N this is all rows; for lower fractions, only rows
        # finite in every retained bin are used.
        block = values[:, valid_bins]
        complete_rows = np.all(np.isfinite(block), axis=1)
        block = block[complete_rows]
        n_used = block.shape[0]
        if n_used < 2:
            valid_bins[:] = False
            valid_indices = np.array([], dtype=int)
        else:
            centre = np.mean(block, axis=0)
            delta = block - centre
            cov_block = (n_used - 1.0) / n_used * (delta.T @ delta)
            covariance[np.ix_(valid_bins, valid_bins)] = cov_block

    standard_error = np.full(n_bins, np.nan, dtype=float)
    diag = np.diag(covariance)
    good_diag = np.isfinite(diag) & (diag >= 0)
    standard_error[good_diag] = np.sqrt(diag[good_diag])
    return covariance, standard_error, valid_bins


def correlation_from_covariance(covariance: np.ndarray) -> np.ndarray:
    """Convert a covariance matrix to a correlation matrix, preserving NaNs."""
    cov = np.asarray(covariance, dtype=float)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError("covariance must be a square 2-D matrix")
    diagonal = np.diag(cov)
    sigma = np.sqrt(np.where(np.isfinite(diagonal) & (diagonal > 0),
                             diagonal, np.nan))
    denominator = np.outer(sigma, sigma)
    corr = np.divide(
        cov, denominator,
        out=np.full_like(cov, np.nan),
        where=np.isfinite(cov) & np.isfinite(denominator) & (denominator > 0),
    )
    good = np.isfinite(sigma)
    corr[np.ix_(good, good)] = np.clip(corr[np.ix_(good, good)], -1.0, 1.0)
    return corr


def generalized_least_squares(
    design: np.ndarray,
    values: np.ndarray,
    covariance: np.ndarray,
    *,
    rcond: float = 1e-10,
):
    """Return GLS coefficients, coefficient covariance and chi-square.

    This routine expects the caller to provide a finite positive-semidefinite
    covariance matrix for the selected data vector.
    """
    x = np.asarray(design, dtype=float)
    y = np.asarray(values, dtype=float)
    cov = np.asarray(covariance, dtype=float)
    if x.ndim != 2 or y.ndim != 1 or x.shape[0] != y.size:
        raise ValueError("design must be (n,p) and values must be (n,)")
    if cov.shape != (y.size, y.size):
        raise ValueError("covariance shape must match the data vector")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))
            and np.all(np.isfinite(cov))):
        raise ValueError("GLS inputs must be finite")
    if not np.allclose(cov, cov.T, rtol=1e-7, atol=1e-12):
        raise ValueError("covariance must be symmetric")

    inverse = np.linalg.pinv(cov, rcond=rcond, hermitian=True)
    normal = x.T @ inverse @ x
    parameter_covariance = np.linalg.pinv(normal, rcond=rcond, hermitian=True)
    beta = parameter_covariance @ (x.T @ inverse @ y)
    residual = y - x @ beta
    chi2 = float(residual.T @ inverse @ residual)
    return beta, parameter_covariance, chi2
