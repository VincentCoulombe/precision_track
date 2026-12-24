"""Fallback for the three filterpy names imported by the vendored OC-SORT ``kalmanfilter.py``.

Used only when filterpy (requirements/tests.txt) is not installed. ``reshape_z`` is copied
verbatim from filterpy 1.4.5 (filterpy/common/helpers.py, MIT License, (c) 2015 Roger R.
Labbe Jr) and is the only one of the three on the predict/update path. ``logpdf`` and
``pretty_str`` are only used by likelihood properties and ``__repr__``, which the parity
test never calls, so they raise if reached.
"""

import sys
import types

import numpy as np


def reshape_z(z, dim_z, ndim):
    """ensure z is a (dim_z, 1) shaped vector"""

    z = np.atleast_2d(z)
    if z.shape[1] == dim_z:
        z = z.T

    if z.shape != (dim_z, 1):
        raise ValueError("z must be convertible to shape ({}, 1)".format(dim_z))

    if ndim == 1:
        z = z[:, 0]

    if ndim == 0:
        z = z[0, 0]

    return z


def _not_vendored(*args, **kwargs):
    raise NotImplementedError("Install filterpy (requirements/tests.txt) to use this function.")


def install() -> bool:
    """Register the fallback as ``filterpy`` if the real package is missing. Returns True if it did."""
    try:
        import filterpy.common  # noqa: F401
        import filterpy.stats  # noqa: F401

        return False
    except ImportError:
        pass
    package = types.ModuleType("filterpy")
    common = types.ModuleType("filterpy.common")
    stats = types.ModuleType("filterpy.stats")
    common.reshape_z, common.pretty_str, stats.logpdf = reshape_z, _not_vendored, _not_vendored
    package.common, package.stats = common, stats
    sys.modules.update({"filterpy": package, "filterpy.common": common, "filterpy.stats": stats})
    return True
