# -*- coding: utf-8 -*-
#
# "TheVirtualBrain - Widgets" package
#
# (c) 2022-2026, TVB Widgets Team
#

import os
import re

import numpy as np

from xai_components.utils import chain_list, maybe_parse_literal, parse_array_literal


def strip_literal_quotes(value):
    """Strip matching surrounding single or double quotes from a string value."""
    if value is None:
        return ""
    text = str(value).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        return text[1:-1].strip()
    return text


def normalize_xircuits_stem(xircuits_filename):
    """Return normalized workflow stem with directories, ``.xircuits``, and non-word chars sanitized."""
    cleaned = strip_literal_quotes(xircuits_filename)
    if not cleaned:
        return ""
    base = os.path.basename(cleaned)
    if base.endswith(".xircuits"):
        base = base[:-len(".xircuits")]
    if not base:
        return ""
    return re.sub(r"\W", "_", base)


def parse_optional_array(value, dtype=np.float64):
    """Convert list/ndarray/string literal to a numpy array when non-None."""
    if value is None:
        return None
    if isinstance(value, str) and strip_literal_quotes(value) in ("", "None"):
        return None
    parsed = maybe_parse_literal(value)
    if parsed is None:
        return None
    return np.asarray(parsed, dtype=dtype)


def parse_optional_str_or_list(value):
    """Parse list-like strings (e.g. ``'["a", "b"]'``) while preserving bare strings."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if text.startswith(("[", "(")):
            return list(parse_array_literal(text))
        return text
    if isinstance(value, (list, tuple, np.ndarray)):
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
            if is_hpc_launch:
                path = os.path.abspath(f"output_hpc_{stem}")
                os.makedirs(path, exist_ok=True)
                return path
            if stem != "":
                try:
                    from tvbextxircuits.utils import get_base_dir_web
                    base_dir_web = get_base_dir_web()
                except Exception:
                    base_dir_web = "/drive" if os.path.isdir("/drive") else os.getcwd()

                base_root = os.path.join(base_dir_web, "output")
                path = os.path.abspath(os.path.join(base_root, f"output_{stem}"))
                os.makedirs(path, exist_ok=True)
                return path

    return None
