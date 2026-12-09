# -*- coding: utf-8 -*-
#
# "TheVirtualBrain - Widgets" package
#
# (c) 2022-2026, TVB Widgets Team
#

import ast
import math
import os
import re
import numpy  # DO NOT remove this; needed when Numpy Array Literals are used
import numpy as np
from inspect import isclass
from tvb.basic.neotraits._attr import NArray, Final
from tvb.basic.neotraits._core import HasTraits
from tvb.datatypes.equations import Equation

from xai_components.base import OutArg, InArg
from xai_components.logger.builder import get_logger

LOGGER = get_logger(__name__)

TYPE_STR = 'Type'
GID_STR = 'gid'

_ALLOWED_NUMPY_DTYPE_NAMES = {
    'float': float,
    'int': int,
    'bool': bool,
    'float32': np.float32,
    'float64': np.float64,
    'int32': np.int32,
    'int64': np.int64,
    'int_': np.int_,
    'uint8': np.uint8,
    'bool_': np.bool_,
}

_MAX_LITERAL_ELEMENTS = 1_000_000
_MAX_LITERAL_NBYTES = 64 * 1024 * 1024

_POSITIONAL_DTYPE_INDEX = {
    'array': 1,
    'asarray': 1,
    'zeros': 1,
    'ones': 1,
    'full': 2,
    'eye': 3,
    'arange': 3,
    'linspace': 5,
}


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


def _validate_literal_dtype(dtype_spec):
    """Validate that ``dtype_spec`` resolves to a plain scalar numeric/bool NumPy dtype."""
    try:
        dt = np.dtype(dtype_spec)
    except TypeError as exc:
        raise ValueError(f"Unsupported dtype in array literal: {dtype_spec!r}") from exc
    if (
        dt.subdtype is not None
        or dt.fields is not None
        or dt.kind not in ('b', 'i', 'u', 'f', 'c')
        or dt.itemsize > 16
    ):
        raise ValueError(f"Unsupported dtype in array literal: {dtype_spec!r}")
    return dt

_ALLOWED_NUMPY_FUNCS = {
    'array': np.array,
    'asarray': np.asarray,
    'ones': np.ones,
    'zeros': np.zeros,
    'eye': np.eye,
    'full': np.full,
    'arange': np.arange,
    'linspace': np.linspace,
}


def _check_literal_element_limit(func_name, args, kwargs):
    """Guard shape/range-based NumPy literal constructors against huge allocations."""
    pos_dtype_idx = _POSITIONAL_DTYPE_INDEX.get(func_name)
    if pos_dtype_idx is not None and len(args) > pos_dtype_idx and args[pos_dtype_idx] is not None:
        _validate_literal_dtype(args[pos_dtype_idx])

    if func_name in ('zeros', 'ones', 'full'):
        shape = args[0] if args else kwargs.get('shape')
        if isinstance(shape, (int, np.integer)) and not isinstance(shape, bool):
            count = int(shape)
        elif isinstance(shape, (list, tuple)) and all(
            isinstance(d, (int, np.integer)) and not isinstance(d, bool) for d in shape
        ):
            count = math.prod(int(d) for d in shape) if shape else 1
        else:
            count = None
        if count is not None and count > _MAX_LITERAL_ELEMENTS:
            raise ValueError(
                f"Array literal {func_name} size {count} exceeds limit {_MAX_LITERAL_ELEMENTS}."
            )
    elif func_name == 'eye':
        n = args[0] if args else kwargs.get('N')
        m = args[1] if len(args) >= 2 else kwargs.get('M', n)
        if m is None:
            m = n
        if (
            isinstance(n, (int, np.integer))
            and not isinstance(n, bool)
            and isinstance(m, (int, np.integer))
            and not isinstance(m, bool)
        ):
            n_int, m_int = int(n), int(m)
            count = n_int * m_int
            if n_int > 0 and m_int > 0 and count > _MAX_LITERAL_ELEMENTS:
                raise ValueError(
                    f"Array literal eye size {count} exceeds limit {_MAX_LITERAL_ELEMENTS}."
                )
    elif func_name == 'linspace':
        start = args[0] if len(args) >= 1 else kwargs.get('start')
        stop = args[1] if len(args) >= 2 else kwargs.get('stop')
        num = args[2] if len(args) >= 3 else kwargs.get('num', 50)
        if isinstance(num, (int, np.integer)) and not isinstance(num, bool):
            base_elems = 1
            if start is not None and stop is not None:
                try:
                    bshape = np.broadcast_shapes(np.shape(start), np.shape(stop))
                    base_elems = math.prod(bshape) if bshape else 1
                except ValueError:
                    base_elems = 1
            count = base_elems * max(0, int(num))
            if count > _MAX_LITERAL_ELEMENTS:
                raise ValueError(
                    f"Array literal linspace size {count} exceeds limit {_MAX_LITERAL_ELEMENTS}."
                )
    elif func_name == 'arange':
        start, stop, step = None, None, kwargs.get('step', 1)
        if len(args) == 1 and 'stop' not in kwargs:
            start, stop = kwargs.get('start', 0), args[0]
        elif len(args) >= 2:
            start, stop = args[0], args[1]
            if len(args) >= 3:
                step = args[2]
        elif 'stop' in kwargs:
            start, stop = kwargs.get('start', 0), kwargs['stop']
        if (
            all(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) for v in (start, stop, step))
            and float(step) != 0.0
        ):
            est = max(0.0, (float(stop) - float(start)) / float(step))
            if est > _MAX_LITERAL_ELEMENTS:
                raise ValueError(
                    f"Array literal arange size {int(math.ceil(est))} exceeds limit {_MAX_LITERAL_ELEMENTS}."
                )


def _eval_dtype_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return _validate_literal_dtype(node.value)
    if isinstance(node, ast.Name) and node.id in _ALLOWED_NUMPY_DTYPE_NAMES:
        return np.dtype(_ALLOWED_NUMPY_DTYPE_NAMES[node.id])
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id in ('numpy', 'np')
        and node.attr in _ALLOWED_NUMPY_DTYPE_NAMES
    ):
        return np.dtype(_ALLOWED_NUMPY_DTYPE_NAMES[node.attr])
    raise ValueError(f"Unsupported dtype expression in array literal: {ast.dump(node)}")


def _eval_array_ast(node):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp):
        operand = _eval_array_ast(node.operand)
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.USub):
            return -operand
        raise ValueError(f"Unsupported unary operator in literal: {ast.dump(node)}")
    if isinstance(node, ast.List):
        return [_eval_array_ast(el) for el in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_eval_array_ast(el) for el in node.elts)
    if isinstance(node, ast.Dict):
        out = {}
        for k, v in zip(node.keys, node.values):
            if k is None:
                raise ValueError("Dict unpacking (**d) is not supported in literals.")
            out[_eval_array_ast(k)] = _eval_array_ast(v)
        return out
    if isinstance(node, ast.Set):
        return {_eval_array_ast(el) for el in node.elts}
    if isinstance(node, ast.Call):
        func_name = None
        if isinstance(node.func, ast.Name):
            func_name = node.func.id
        elif (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in ('numpy', 'np')
        ):
            func_name = node.func.attr
        if func_name not in _ALLOWED_NUMPY_FUNCS:
            raise ValueError(f"Unsupported call in array literal: {ast.dump(node.func)}")
        args = [_eval_array_ast(arg) for arg in node.args]
        kwargs = {}
        for kw in node.keywords:
            if kw.arg is None:
                raise ValueError("Starred kwargs are not supported in array literals.")
            if kw.arg == 'dtype':
                kwargs['dtype'] = _eval_dtype_node(kw.value)
            else:
                kwargs[kw.arg] = _eval_array_ast(kw.value)
        _check_literal_element_limit(func_name, args, kwargs)
        result = _ALLOWED_NUMPY_FUNCS[func_name](*args, **kwargs)
        if isinstance(result, np.ndarray) and (
            result.size > _MAX_LITERAL_ELEMENTS or result.nbytes > _MAX_LITERAL_NBYTES
        ):
            raise ValueError(
                f"Array literal size {result.size} ({result.nbytes} bytes) exceeds limits "
                f"({_MAX_LITERAL_ELEMENTS} elements, {_MAX_LITERAL_NBYTES} bytes)."
            )
        return result
    raise ValueError(f"Unsupported expression in array literal: {ast.dump(node)}")


def parse_array_literal(value):
    """Safely parse stringified Python or NumPy array literals without arbitrary eval."""
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        raise ValueError("Cannot parse empty array literal string.")
    tree = ast.parse(text, mode='eval')
    return _eval_array_ast(tree.body)


def maybe_parse_literal(value):
    """Parse stringified Python/NumPy literals while leaving non-strings untouched."""
    if isinstance(value, str):
        return parse_array_literal(value)
    return value


def chain_list(previous, item):
    """Return a fresh list combining ``previous`` and ``item`` without mutating ``previous``."""
    if previous is None:
        return [item]
    return list(previous) + [item]


def should_set_attr(attr_value):
    """
    Check to see if an attribute should be set by the user or
    the default value should be kept
    """
    attr_name = attr_value.field_name
    if attr_name.lower() == 'gid':  # don't need to set the gid of an object in a Xircuits component
        return False
    if isinstance(attr_value, Final):  # if attr is Final, do not attempt to set it again
        return False

    return True


def set_defaults(component, tvb_datatype):
    # always set done attribute on False
    setattr(component, 'done', False)

    for attr in tvb_datatype.declarative_attrs:
        attr_value = getattr(tvb_datatype, attr)
        attr_default = attr_value.default
        # if default is a HasTraits class or lambda function
        if (isclass(attr_default) and issubclass(attr_value.field_type, HasTraits)) or \
                (callable(attr_default) and attr_default.__name__ == '<lambda>'):
            attr_default = attr_default()
        if should_set_attr(attr_value):
            setattr(component, attr, InArg(attr_default))

    # also set the output arg
    out_arg_name = tvb_datatype.__name__
    out_arg_name = out_arg_name[0].lower() + out_arg_name[1:]
    setattr(component, out_arg_name, OutArg(None))


def set_values(component, tvb_object, preserve_2d_attrs=()):
    cls = type(tvb_object)
    preserve_2d_set = set(preserve_2d_attrs or ())
    for attr in cls.declarative_attrs:
        attr_value = getattr(cls, attr)
        if should_set_attr(attr_value):
            port = getattr(component, attr, None)
            if port is None:
                continue
            xircuits_value = port.value if hasattr(port, 'value') else port
            # if attribute in TVB is of type NArray, the value coming from Xircuits workflow must be converted to
            # numpy.array  to be able to set it on the TVB object
            if isinstance(attr_value, NArray):
                # if default for attr is None and was not set by user do not attempt to set it
                if xircuits_value is None:
                    continue
                preserve_2d = (
                    attr in preserve_2d_set
                    or attr == 'mode_map'
                    or getattr(attr_value, 'ndim', None) == 2
                )
                if isinstance(xircuits_value, str):
                    xircuits_value = parse_array_literal(xircuits_value)
                if preserve_2d:
                    is_raw_ndarray = isinstance(xircuits_value, np.ndarray)
                    arr = xircuits_value if is_raw_ndarray else np.asarray(xircuits_value)
                    if arr.ndim < 2:
                        arr = np.atleast_2d(arr)
                    target_dtype = np.dtype(attr_value.dtype)
                    if arr.dtype != target_dtype:
                        if np.issubdtype(target_dtype, np.integer) and np.issubdtype(arr.dtype, np.floating):
                            if np.all(np.isfinite(arr)) and np.array_equal(arr, np.trunc(arr)):
                                arr = arr.astype(target_dtype)
                        elif not is_raw_ndarray or np.can_cast(arr.dtype, target_dtype, 'safe'):
                            arr = arr.astype(target_dtype)
                    xircuits_value = arr
                else:
                    # if value set by a user not a numpy array, we must create it using the float/int provided
                    if type(xircuits_value) != np.ndarray:
                        dtype = attr_value.dtype.name  # needed for NArrays of int type
                        xircuits_value = np.array(object=[xircuits_value], dtype=np.dtype(dtype))
                        # after converting to np.ndarryay, the resulting shape might be (1,1),
                        # which cannot be used in TVB computations, so a reshaping is needed
                    if xircuits_value.shape == (1, 1):
                        xircuits_value = xircuits_value.reshape((1,))
            setattr(tvb_object, attr, xircuits_value)


def print_component_summary(traited_obj):
    component_summary = '\n== COMPONENT SUMMARY ==\n {\n'
    hastraits_summary = traited_obj.summary_info()

    # this if is needed because Connectivity doesn't add its type in its summary_info() method
    if TYPE_STR not in hastraits_summary.keys():
        cls = type(traited_obj)
        component_summary += f'"{TYPE_STR}": "{cls.__name__}",\n'

    for attr_name, attr in hastraits_summary.items():
        component_summary += f'"{attr_name}": "{attr}",\n'

    # this if is needed because Connectivity doesn't add its gid in its summary_info() method
    if GID_STR not in hastraits_summary.keys():
        gid_value = repr(traited_obj.gid)
        component_summary += f'"{GID_STR}": "{gid_value}"\n'
    component_summary += "}"
    LOGGER.info(component_summary)
