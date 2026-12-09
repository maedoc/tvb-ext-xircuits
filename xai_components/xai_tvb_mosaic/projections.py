# -*- coding: utf-8 -*-
#
# "TheVirtualBrain - Widgets" package
#
# (c) 2022-2026, TVB Widgets Team
#

import copy
from typing import Union

import numpy
from tvb.simulator.mosaic import InterProjection, IntraProjection, Subnetwork
from tvb.simulator.mosaic.inter_projection import _is_str_cvar_spec

from xai_components.base import Component, InArg, InCompArg, OutArg, xai_component
from xai_components.utils import print_component_summary

from ._helpers import (
    chain_list,
    coerce_int_cvar_array,
    parse_1d_float_array,
    parse_cvar_spec,
    parse_mode_map,
    to_csr_matrix,
)


def _coerce_mode_map_for_inter_projection(mode_map_arr):
    """Convert 2D float64 ``mode_map`` to the dtype accepted by ``InterProjection.mode_map``."""
    if mode_map_arr is None:
        return None
    target_dtype = numpy.dtype(getattr(InterProjection.mode_map, "dtype", numpy.int_))
    if numpy.issubdtype(target_dtype, numpy.integer):
        if not numpy.array_equal(mode_map_arr, numpy.trunc(mode_map_arr)):
            raise ValueError(
                "InterProjection.mode_map requires integer-valued entries when using TVB's integer NArray trait."
            )
    return numpy.ascontiguousarray(mode_map_arr.astype(target_dtype))


@xai_component(color='rgb(0, 153, 153)')
class MosaicIntraProjection(Component):
    """Build a Mosaic ``IntraProjection`` coupling nodes within a single ``Subnetwork``."""

    source_cvar: InArg[Union[str, int, list, numpy.ndarray]]
    target_cvar: InArg[Union[str, int, list, numpy.ndarray]]
    weights: InArg[any]
    lengths: InArg[any]
    scale: InArg[float]
    target_scales: InArg[Union[list, numpy.ndarray]]
    cv: InArg[float]
    dt: InArg[float]
    cfun: InArg[any]
    previous_projections: InArg[list]

    intraProjection: OutArg[IntraProjection]
    projections_list: OutArg[list]

    def __init__(self):
        super().__init__()
        self.done = False
        self.next = None
        self.source_cvar.value = 0
        self.target_cvar.value = 0
        self.scale.value = 1.0

    def execute(self, ctx) -> None:
        src_cvar = parse_cvar_spec(self.source_cvar.value)
        tgt_cvar = parse_cvar_spec(self.target_cvar.value)
        weights = to_csr_matrix(self.weights.value, name="weights")
        lengths = to_csr_matrix(self.lengths.value, name="lengths")
        scale = 1.0 if self.scale.value is None else float(self.scale.value)
        if not numpy.isfinite(scale):
            raise ValueError(f"MosaicIntraProjection 'scale' must be finite, got {scale}.")
        target_scales = parse_1d_float_array(self.target_scales.value, name="target_scales")

        kwargs = {"scale": scale}
        pending_src = None
        pending_tgt = None

        if src_cvar is not None:
            if _is_str_cvar_spec(src_cvar):
                pending_src = src_cvar
            else:
                kwargs["source_cvar"] = coerce_int_cvar_array(src_cvar, name="source_cvar")

        if tgt_cvar is not None:
            if _is_str_cvar_spec(tgt_cvar):
                pending_tgt = tgt_cvar
            else:
                kwargs["target_cvar"] = coerce_int_cvar_array(tgt_cvar, name="target_cvar")

        if weights is not None:
            kwargs["weights"] = weights
        if lengths is not None:
            kwargs["lengths"] = lengths
        if target_scales is not None:
            kwargs["target_scales"] = target_scales
        if self.cv.value is not None:
            cv_val = float(self.cv.value)
            if not numpy.isfinite(cv_val) or cv_val <= 0.0:
                raise ValueError(
                    f"MosaicIntraProjection 'cv' must be positive and finite, got {cv_val}."
                )
            kwargs["cv"] = cv_val
        if self.dt.value is not None:
            dt_val = float(self.dt.value)
            if not numpy.isfinite(dt_val) or dt_val <= 0.0:
                raise ValueError(
                    f"MosaicIntraProjection 'dt' must be positive and finite, got {dt_val}."
                )
            kwargs["dt"] = dt_val
        if self.cfun.value is not None:
            kwargs["cfun"] = copy.deepcopy(self.cfun.value)

        proj = IntraProjection(**kwargs)
        if pending_src is not None:
            object.__setattr__(proj, "_pending_source_cvar", pending_src)
        if pending_tgt is not None:
            object.__setattr__(proj, "_pending_target_cvar", pending_tgt)

        self.intraProjection.value = proj
        self.projections_list.value = chain_list(self.previous_projections.value, proj)
        print_component_summary(proj)


@xai_component(color='rgb(0, 153, 153)')
class MosaicInterProjection(Component):
    """Build a Mosaic ``InterProjection`` coupling two ``Subnetwork`` instances."""

    source: InCompArg[Subnetwork]
    target: InCompArg[Subnetwork]
    source_cvar: InArg[Union[str, int, list, numpy.ndarray]]
    target_cvar: InArg[Union[str, int, list, numpy.ndarray]]
    mode_map: InArg[Union[str, list, numpy.ndarray]]
    weights: InArg[any]
    lengths: InArg[any]
    scale: InArg[float]
    target_scales: InArg[Union[list, numpy.ndarray]]
    cv: InArg[float]
    dt: InArg[float]
    cfun: InArg[any]
    previous_projections: InArg[list]

    interProjection: OutArg[InterProjection]
    projections_list: OutArg[list]

    def __init__(self):
        super().__init__()
        self.done = False
        self.next = None
        self.source_cvar.value = 0
        self.target_cvar.value = 0
        self.scale.value = 1.0

    def execute(self, ctx) -> None:
        source = self.source.value
        target = self.target.value
        if source is None:
            raise ValueError("MosaicInterProjection requires a 'source' Subnetwork.")
        if target is None:
            raise ValueError("MosaicInterProjection requires a 'target' Subnetwork.")
        if getattr(source, "model", None) is not None:
            source.model.configure()
        if getattr(target, "model", None) is not None:
            target.model.configure()

        src_cvar = parse_cvar_spec(self.source_cvar.value)
        tgt_cvar = parse_cvar_spec(self.target_cvar.value)
        mode_map_2d = parse_mode_map(self.mode_map.value)
        mode_map_tvb = _coerce_mode_map_for_inter_projection(mode_map_2d)
        weights = to_csr_matrix(self.weights.value, name="weights")
        lengths = to_csr_matrix(self.lengths.value, name="lengths")
        scale = 1.0 if self.scale.value is None else float(self.scale.value)
        if not numpy.isfinite(scale):
            raise ValueError(f"MosaicInterProjection 'scale' must be finite, got {scale}.")
        target_scales = parse_1d_float_array(self.target_scales.value, name="target_scales")

        dt_val = self.dt.value
        if dt_val is None and lengths is not None and numpy.any(lengths.data != 0):
            if getattr(source, "scheme", None) is not None:
                dt_val = float(source.scheme.dt)

        kwargs = {
            "source": source,
            "target": target,
            "scale": scale,
        }
        if src_cvar is not None:
            kwargs["source_cvar"] = (
                src_cvar
                if _is_str_cvar_spec(src_cvar)
                else coerce_int_cvar_array(src_cvar, name="source_cvar")
            )
        if tgt_cvar is not None:
            kwargs["target_cvar"] = (
                tgt_cvar
                if _is_str_cvar_spec(tgt_cvar)
                else coerce_int_cvar_array(tgt_cvar, name="target_cvar")
            )
        if mode_map_tvb is not None:
            kwargs["mode_map"] = mode_map_tvb
        if weights is not None:
            kwargs["weights"] = weights
        if lengths is not None:
            kwargs["lengths"] = lengths
        if target_scales is not None:
            kwargs["target_scales"] = target_scales
        if self.cv.value is not None:
            cv_val = float(self.cv.value)
            if not numpy.isfinite(cv_val) or cv_val <= 0.0:
                raise ValueError(
                    f"MosaicInterProjection 'cv' must be positive and finite, got {cv_val}."
                )
            kwargs["cv"] = cv_val
        if dt_val is not None:
            dt_val = float(dt_val)
            if not numpy.isfinite(dt_val) or dt_val <= 0.0:
                raise ValueError(
                    f"MosaicInterProjection 'dt' must be positive and finite, got {dt_val}."
                )
            kwargs["dt"] = dt_val
        if self.cfun.value is not None:
            kwargs["cfun"] = copy.deepcopy(self.cfun.value)

        proj = InterProjection(**kwargs)
        self.interProjection.value = proj
        self.projections_list.value = chain_list(self.previous_projections.value, proj)
        print_component_summary(proj)
