# -*- coding: utf-8 -*-
#
# "TheVirtualBrain - Widgets" package
#
# (c) 2022-2026, TVB Widgets Team
#

import os

import numpy as np

from xai_components.utils import (
    chain_list,
    maybe_parse_literal,
    normalize_xircuits_stem,
    parse_array_literal,
    strip_literal_quotes,
)


def _contains_bool(obj):
    """Return True if ``obj`` is or contains any Python/NumPy boolean value."""
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        return obj.dtype == np.bool_ or (
            obj.dtype == object and any(_contains_bool(el) for el in obj.flat)
        )
    if isinstance(obj, (list, tuple)):
        return any(_contains_bool(el) for el in obj)
    return False


def parse_optional_literal(value):
    """Return None for None/empty/'None' strings, otherwise parse Python/NumPy literals."""
    if value is None:
        return None
    if isinstance(value, str) and strip_literal_quotes(value) in ("", "None"):
        return None
    return maybe_parse_literal(value)


def parse_optional_bool(value, default=False):
    """Parse optional boolean values including stringified literals safely."""
    if value is None:
        return bool(default)
    if isinstance(value, str):
        text = strip_literal_quotes(value)
        if text in ("", "None"):
            return bool(default)
        low = text.lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
        raise ValueError(f"Cannot parse boolean value from {value!r}.")
    return bool(value)


def parse_optional_array(value, dtype=np.float64):
    """Convert list/ndarray/string literal to a numpy array when non-None."""
    if value is None:
        return None
    if isinstance(value, str) and strip_literal_quotes(value) in ("", "None"):
        return None
    parsed = maybe_parse_literal(value)
    if parsed is None:
        return None
    target_dtype = np.dtype(dtype) if dtype is not None else None
    if target_dtype is not None and target_dtype != np.bool_ and _contains_bool(parsed):
        raise ValueError("Boolean values cannot be converted to a numeric array.")
    return np.asarray(parsed, dtype=dtype)


def parse_optional_str_or_list(value):
    """Parse list-like strings (e.g. ``'["a", "b"]'``) while preserving bare strings."""
    if value is None:
        return None
    if isinstance(value, str):
        if strip_literal_quotes(value) in ("", "None"):
            return None
        text = value.strip()
        if text.startswith(("[", "(", "np.", "numpy.")):
            parsed = parse_array_literal(text)
            if isinstance(parsed, np.ndarray):
                return [parsed.item()] if parsed.ndim == 0 else list(parsed)
            return list(parsed) if isinstance(parsed, (list, tuple)) else [parsed]
        return text
    if isinstance(value, np.ndarray):
        return [value.item()] if value.ndim == 0 else list(value)
    if isinstance(value, (list, tuple)):
        return list(value)
    return value


def resolve_sbi_output_dir(output_dir, ctx=None):
    """Resolve and create the SBI artifact output directory consistently with Xircuits viewers."""
    cleaned_out = strip_literal_quotes(output_dir)
    if cleaned_out and cleaned_out != "None":
        path = os.path.abspath(os.path.expanduser(cleaned_out))
        os.makedirs(path, exist_ok=True)
        return path

    if isinstance(ctx, dict):
        ctx_dir = strip_literal_quotes(ctx.get("output_dir"))
        if ctx_dir and ctx_dir != "None":
            path = os.path.abspath(os.path.expanduser(ctx_dir))
            os.makedirs(path, exist_ok=True)
            return path

        args = ctx.get("args")
        if args is not None:
            is_hpc_launch = bool(getattr(args, "is_hpc_launch", False))
            stem = normalize_xircuits_stem(getattr(args, "xircuits_filename", "") or "")
            if stem != "":
                if is_hpc_launch:
                    path = os.path.abspath(f"output_hpc_{stem}")
                    os.makedirs(path, exist_ok=True)
                    return path
                from tvbextxircuits.utils import get_base_dir_web

                base_root = os.path.join(get_base_dir_web(), "output")
                path = os.path.abspath(os.path.join(base_root, f"output_{stem}"))
                os.makedirs(path, exist_ok=True)
                return path

    return None
