# -*- coding: utf-8 -*-
#
# "TheVirtualBrain - Widgets" package
#
# (c) 2022-2026, TVB Widgets Team
#

import copy
from typing import Union

import numpy
from tvb.inference.priors import (
    BoxUniform,
    Gamma,
    LogNormal,
    Normal,
    ProductPrior,
    TruncatedNormal,
)

from xai_components.base import Component, InArg, InCompArg, OutArg, xai_component

from ._common import (
    chain_list,
    parse_optional_array,
    parse_optional_str_or_list,
)


def _parse_nonempty_1d(value, label):
    arr = parse_optional_array(value, dtype=numpy.float64)
    if arr is None:
        raise ValueError(f"{label} must not be None or empty.")
    if arr.ndim > 1:
        raise ValueError(f"{label} must be a scalar or 1D array, got shape {arr.shape}.")
    flat = arr.reshape(-1)
    if flat.size == 0:
        raise ValueError(f"{label} must not be empty.")
    if not numpy.all(numpy.isfinite(flat)):
        raise ValueError(f"{label} entries must be finite.")
    return flat


def _expand_names(name_spec, dim):
    parsed = parse_optional_str_or_list(name_spec)
    if parsed is None:
        return None
    if isinstance(parsed, list):
        return [str(n) for n in parsed]
    s = str(parsed)
    if dim == 1:
        return [s]
    return [f"{s}_{i}" for i in range(dim)]


def _split_name_and_transform_kwargs(name_spec, transform_spec):
    kwargs = {}
    parsed_name = parse_optional_str_or_list(name_spec)
    if isinstance(parsed_name, list):
        kwargs["names"] = [str(n) for n in parsed_name]
    elif parsed_name is not None:
        kwargs["name"] = str(parsed_name)

    parsed_tr = parse_optional_str_or_list(transform_spec)
    if isinstance(parsed_tr, list):
        kwargs["transforms"] = [str(t) for t in parsed_tr]
    elif parsed_tr is not None:
        kwargs["transform"] = str(parsed_tr)
    return kwargs


@xai_component(color='rgb(153, 51, 204)')
class UniformPrior(Component):
    """Create a ``BoxUniform`` prior over ``[low, high]``."""

    name: InArg[Union[str, list]]
    low: InCompArg[Union[float, list, numpy.ndarray]]
    high: InCompArg[Union[float, list, numpy.ndarray]]
    transform: InArg[Union[str, list]]
    previous_priors: InArg[list]

    prior: OutArg[BoxUniform]
    priors_list: OutArg[list]

    def __init__(self):
        super().__init__()
        self.done = False
        self.next = None
        self.name.value = 'theta_0'
        self.transform.value = 'identity'

    def execute(self, ctx) -> None:
        low_arr = _parse_nonempty_1d(self.low.value, "UniformPrior 'low'")
        high_arr = _parse_nonempty_1d(self.high.value, "UniformPrior 'high'")
        if low_arr.shape != high_arr.shape:
            raise ValueError(
                f"UniformPrior 'low' and 'high' must have identical shapes, got {low_arr.shape} vs {high_arr.shape}."
            )
        if numpy.any(low_arr >= high_arr):
            raise ValueError("UniformPrior requires low < high for all entries.")
        dim = int(low_arr.size)

        names = _expand_names(self.name.value, dim)
        tr_spec = parse_optional_str_or_list(self.transform.value)
        prior = BoxUniform(low_arr, high_arr, names=names, transforms=tr_spec)

        self.prior.value = prior
        self.priors_list.value = chain_list(self.previous_priors.value, prior)


@xai_component(color='rgb(153, 51, 204)')
class GammaPrior(Component):
    """Create a ``Gamma`` prior parameterized by ``shape`` and ``rate``."""

    name: InArg[Union[str, list]]
    shape: InCompArg[Union[float, list, numpy.ndarray]]
    rate: InCompArg[Union[float, list, numpy.ndarray]]
    transform: InArg[Union[str, list]]
    previous_priors: InArg[list]

    prior: OutArg[Gamma]
    priors_list: OutArg[list]

    def __init__(self):
        super().__init__()
        self.done = False
        self.next = None
        self.name.value = 'theta_0'
        self.transform.value = 'identity'

    def execute(self, ctx) -> None:
        shape_arr = _parse_nonempty_1d(self.shape.value, "GammaPrior 'shape'")
        rate_arr = _parse_nonempty_1d(self.rate.value, "GammaPrior 'rate'")
        if shape_arr.shape != rate_arr.shape:
            raise ValueError(
                f"GammaPrior 'shape' and 'rate' must have identical shapes, got {shape_arr.shape} vs {rate_arr.shape}."
            )
        if not numpy.all(shape_arr > 0):
            raise ValueError("GammaPrior 'shape' must be strictly positive.")
        if not numpy.all(rate_arr > 0):
            raise ValueError("GammaPrior 'rate' must be strictly positive.")
        kwargs = _split_name_and_transform_kwargs(self.name.value, self.transform.value)
        prior = Gamma(shape_arr, rate_arr, **kwargs)

        self.prior.value = prior
        self.priors_list.value = chain_list(self.previous_priors.value, prior)


@xai_component(color='rgb(153, 51, 204)')
class LogNormalPrior(Component):
    """Create a ``LogNormal`` prior parameterized by log-space ``mu`` and ``sigma``."""

    name: InArg[Union[str, list]]
    mu: InCompArg[Union[float, list, numpy.ndarray]]
    sigma: InCompArg[Union[float, list, numpy.ndarray]]
    transform: InArg[Union[str, list]]
    previous_priors: InArg[list]

    prior: OutArg[LogNormal]
    priors_list: OutArg[list]

    def __init__(self):
        super().__init__()
        self.done = False
        self.next = None
        self.name.value = 'theta_0'
        self.transform.value = 'identity'

    def execute(self, ctx) -> None:
        mu_arr = _parse_nonempty_1d(self.mu.value, "LogNormalPrior 'mu'")
        sigma_arr = _parse_nonempty_1d(self.sigma.value, "LogNormalPrior 'sigma'")
        if mu_arr.shape != sigma_arr.shape:
            raise ValueError(
                f"LogNormalPrior 'mu' and 'sigma' must have identical shapes, got {mu_arr.shape} vs {sigma_arr.shape}."
            )
        if not numpy.all(sigma_arr > 0):
            raise ValueError("LogNormalPrior 'sigma' must be strictly positive.")
        kwargs = _split_name_and_transform_kwargs(self.name.value, self.transform.value)
        prior = LogNormal(mu_arr, sigma_arr, **kwargs)

        self.prior.value = prior
        self.priors_list.value = chain_list(self.previous_priors.value, prior)


@xai_component(color='rgb(153, 51, 204)')
class NormalPrior(Component):
    """Create a ``Normal`` prior, or ``TruncatedNormal`` when both ``low`` and ``high`` are set."""

    name: InArg[Union[str, list]]
    mu: InCompArg[Union[float, list, numpy.ndarray]]
    sigma: InCompArg[Union[float, list, numpy.ndarray]]
    low: InArg[Union[float, list, numpy.ndarray]]
    high: InArg[Union[float, list, numpy.ndarray]]
    transform: InArg[Union[str, list]]
    previous_priors: InArg[list]

    prior: OutArg[any]
    priors_list: OutArg[list]

    def __init__(self):
        super().__init__()
        self.done = False
        self.next = None
        self.name.value = 'theta_0'
        self.transform.value = 'identity'

    def execute(self, ctx) -> None:
        mu_arr = _parse_nonempty_1d(self.mu.value, "NormalPrior 'mu'")
        sigma_arr = _parse_nonempty_1d(self.sigma.value, "NormalPrior 'sigma'")
        if mu_arr.shape != sigma_arr.shape:
            raise ValueError(
                f"NormalPrior 'mu' and 'sigma' must have identical shapes, got {mu_arr.shape} vs {sigma_arr.shape}."
            )
        if not numpy.all(sigma_arr > 0):
            raise ValueError("NormalPrior 'sigma' must be strictly positive.")

        low_raw = parse_optional_array(self.low.value, dtype=numpy.float64)
        high_raw = parse_optional_array(self.high.value, dtype=numpy.float64)
        if (low_raw is None) != (high_raw is None):
            raise ValueError(
                "NormalPrior requires both 'low' and 'high' bounds when truncation is requested; got only one bound."
            )

        kwargs = _split_name_and_transform_kwargs(self.name.value, self.transform.value)

        if low_raw is not None and high_raw is not None:
            low_arr = _parse_nonempty_1d(low_raw, "NormalPrior 'low'")
            high_arr = _parse_nonempty_1d(high_raw, "NormalPrior 'high'")
            if low_arr.size == 1 and mu_arr.size > 1:
                low_arr = numpy.full_like(mu_arr, float(low_arr[0]))
            if high_arr.size == 1 and mu_arr.size > 1:
                high_arr = numpy.full_like(mu_arr, float(high_arr[0]))
            if (
                low_arr.shape != mu_arr.shape
                or high_arr.shape != mu_arr.shape
                or low_arr.shape != high_arr.shape
                or numpy.any(low_arr >= high_arr)
            ):
                raise ValueError(
                    "NormalPrior requires finite truncation bounds matching mu.shape with low < high."
                )
            prior = TruncatedNormal(mu_arr, sigma_arr, low_arr, high_arr, **kwargs)
        else:
            prior = Normal(mu_arr, sigma_arr, **kwargs)

        self.prior.value = prior
        self.priors_list.value = chain_list(self.previous_priors.value, prior)


@xai_component(color='rgb(153, 51, 204)')
class ProductPriorConfig(Component):
    """Combine marginal priors (list, dict, or single prior) into a ``ProductPrior``."""

    priors: InCompArg[any]
    param_names: InArg[list]
    transforms: InArg[list]

    product_prior: OutArg[ProductPrior]
    param_names_out: OutArg[list]

    def __init__(self):
        super().__init__()
        self.done = False
        self.next = None

    def execute(self, ctx) -> None:
        raw_priors = self.priors.value
        if raw_priors is None:
            raise ValueError("ProductPriorConfig requires a 'priors' input.")

        eff_names = parse_optional_str_or_list(self.param_names.value)
        if isinstance(eff_names, str):
            eff_names = [eff_names]

        if isinstance(raw_priors, dict):
            if not raw_priors:
                raise ValueError("ProductPriorConfig 'priors' dict must not be empty.")
            marginals = [copy.deepcopy(m) for m in raw_priors.values()]
            if eff_names is None:
                derived_names = []
                for key, marg in raw_priors.items():
                    dim = int(getattr(marg, "dim", 1))
                    if dim == 1:
                        derived_names.append(str(key))
                    else:
                        derived_names.extend([f"{key}_{i}" for i in range(dim)])
                eff_names = derived_names
        elif isinstance(raw_priors, (list, tuple)):
            marginals = [copy.deepcopy(m) for m in raw_priors]
        else:
            marginals = [copy.deepcopy(raw_priors)]

        if not marginals:
            raise ValueError("ProductPriorConfig requires at least one prior.")

        tr_raw = parse_optional_str_or_list(self.transforms.value)
        if isinstance(tr_raw, str):
            total_dim = sum(int(getattr(m, "dim", 1)) for m in marginals)
            tr_raw = [tr_raw] * total_dim

        pp = ProductPrior(marginals, names=eff_names, transforms=tr_raw)
        self.product_prior.value = pp
        self.param_names_out.value = list(pp.names)
