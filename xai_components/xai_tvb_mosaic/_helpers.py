# -*- coding: utf-8 -*-
#
# "TheVirtualBrain - Widgets" package
#
# (c) 2022-2026, TVB Widgets Team
#

import re

import numpy as np
from scipy import sparse as sp

from xai_components.utils import chain_list, maybe_parse_literal, parse_array_literal


def is_none_like(value):
    """Return True when ``value`` is ``None`` or a blank / ``'None'`` string literal."""
    if value is None:
        return True
    return isinstance(value, str) and value.strip().strip("'\"") in ("", "None")


def to_csr_matrix(value, name="matrix"):
    """Convert dense 2D array/list/string or sparse matrix/array to floating ``scipy.sparse.csr_matrix``."""
    if is_none_like(value):
        return None
    parsed = maybe_parse_literal(value)
    if parsed is None:
        return None
    if sp.issparse(parsed):
        if parsed.ndim != 2:
            raise ValueError(f"{name} must be a 2D matrix, got shape {parsed.shape}.")
        csr = sp.csr_matrix(parsed)
        if not np.issubdtype(csr.dtype, np.floating):
            csr = csr.astype(np.float64)
        return csr
    arr = np.asarray(parsed, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D matrix, got shape {arr.shape}.")
    return sp.csr_matrix(arr)


def _validate_cvar_parsed(parsed):
    if isinstance(parsed, (bool, np.bool_)):
        raise TypeError("cvar specification cannot be a boolean.")
    if isinstance(parsed, np.ndarray):
        if parsed.dtype == np.bool_:
            raise TypeError("cvar specification array cannot have boolean dtype.")
        return parsed
    if isinstance(parsed, (list, tuple)):
        for item in parsed:
            if isinstance(item, (bool, np.bool_)):
                raise TypeError("cvar specification list cannot contain booleans.")
        return list(parsed)
    return parsed


def parse_cvar_spec(value):
    """Parse coupling-variable specifier preserving string variable names vs literal lists/arrays."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("cvar specification cannot be a boolean.")
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (list, tuple, np.ndarray)):
        return _validate_cvar_parsed(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("cvar specification string cannot be empty.")
        if text.startswith(("[", "(", "numpy.", "np.")):
            return _validate_cvar_parsed(parse_array_literal(text))
        if re.fullmatch(r"[+-]?\d+", text):
            return int(text)
        if text[0] in "+-" and len(text) > 1 and text[1] in "+-":
            raise ValueError(f"Malformed numeric cvar specification: {text!r}.")
        return text
    return value


def coerce_int_cvar_array(value, name="cvar"):
    """Validate integer coupling-variable indices and return a 1D ``np.int_`` ndarray."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} specification cannot be a boolean.")
    if isinstance(value, (list, tuple)):
        for item in value:
            if isinstance(item, (bool, np.bool_)):
                raise TypeError(f"{name} specification list cannot contain booleans.")
    arr = np.atleast_1d(np.asarray(value))
    if arr.dtype == np.bool_:
        raise TypeError(f"{name} specification array cannot have boolean dtype.")
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D integer specification, got shape {arr.shape}.")
    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)) or not np.array_equal(arr, np.trunc(arr)):
            raise ValueError(f"{name} must contain integer values, got non-integer float(s).")
    elif not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"{name} must contain integer values, got dtype {arr.dtype}.")
    return np.atleast_1d(np.asarray(arr, dtype=np.int_))


def parse_mode_map(value):
    """Parse ``mode_map`` input into a strictly 2D ``float64`` ndarray without flattening ``(1, 1)``."""
    if is_none_like(value):
        return None
    parsed = maybe_parse_literal(value)
    if parsed is None:
        return None
    raw_arr = np.asarray(parsed)
    if raw_arr.dtype == np.bool_:
        raise TypeError("mode_map cannot have boolean dtype.")
    arr = np.asarray(raw_arr, dtype=np.float64)
    if arr.ndim == 0:
        arr = arr.reshape((1, 1))
    elif arr.ndim == 1:
        if arr.size == 1:
            arr = arr.reshape((1, 1))
        else:
            raise ValueError(
                f"mode_map must be 2D (n_src_modes, n_tgt_modes), got 1D shape {arr.shape}."
            )
    elif arr.ndim != 2:
        raise ValueError(f"mode_map must be 2D, got shape {arr.shape}.")
    if arr.size == 0 or 0 in arr.shape:
        raise ValueError(f"mode_map must not be empty, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("mode_map entries must be finite.")
    return np.ascontiguousarray(arr, dtype=np.float64)


def parse_1d_float_array(value, name="array"):
    """Parse optional 1D floating array input (list/ndarray/string)."""
    if is_none_like(value):
        return None
    parsed = maybe_parse_literal(value)
    if parsed is None:
        return None
    raw_arr = np.asarray(parsed)
    if raw_arr.dtype == np.bool_:
        raise TypeError(f"{name} cannot have boolean dtype.")
    arr = np.asarray(raw_arr, dtype=np.float64)
    if arr.ndim > 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}.")
    arr = arr.reshape(-1)
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} entries must be finite.")
    return arr
