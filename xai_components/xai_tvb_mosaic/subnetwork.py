# -*- coding: utf-8 -*-
#
# "TheVirtualBrain - Widgets" package
#
# (c) 2022-2026, TVB Widgets Team
#

import copy
from typing import Union

import numpy
from tvb.datatypes.patterns import SpatioTemporalPattern
from tvb.simulator.integrators import HeunDeterministic, Integrator
from tvb.simulator.models.base import Model
from tvb.simulator.monitors import Monitor
from tvb.simulator.mosaic import IntraProjection, Recorder, Stim, Subnetwork
from tvb.simulator.mosaic.cvar_utils import (
    resolve_source_cvar,
    resolve_target_cvar,
    validate_cvar_indices,
    validate_target_cvar_indices,
)

from xai_components.base import Component, InArg, InCompArg, OutArg, xai_component
from xai_components.utils import print_component_summary

from ._helpers import (
    chain_list,
    coerce_int_cvar_array,
    is_none_like,
    maybe_parse_literal,
    to_csr_matrix,
)


def _resolve_pending_intra_cvars(proj, model):
    """Resolve deferred string cvar specs on an ``IntraProjection`` against ``model``."""
    pending_src = getattr(proj, "_pending_source_cvar", None)
    if pending_src is not None:
        resolved_src = resolve_source_cvar(model, pending_src)
        validate_cvar_indices(model, resolved_src)
        proj.source_cvar = resolved_src
        proj._source_cvar_resolved = True
        object.__setattr__(proj, "_pending_source_cvar", None)

    pending_tgt = getattr(proj, "_pending_target_cvar", None)
    if pending_tgt is not None:
        resolved_tgt = resolve_target_cvar(model, pending_tgt)
        validate_target_cvar_indices(model, resolved_tgt)
        proj.target_cvar = resolved_tgt
        proj._target_cvar_resolved = True
        object.__setattr__(proj, "_pending_target_cvar", None)


def _attach_stimulus_item(subnet, item):
    """Safely attach a stimulus entry (``Stim``, dict, tuple, or pattern) to ``subnet``."""
    if isinstance(item, Stim):
        memo = (
            {id(item.target): subnet}
            if item.target is not None
            else {}
        )
        stim_copy = copy.deepcopy(item, memo)
        if stim_copy.target is not subnet:
            stim_copy.target = subnet
        if isinstance(subnet.stimuli, tuple):
            subnet.stimuli = list(subnet.stimuli)
        subnet.stimuli.append(stim_copy)
        return

    if isinstance(item, dict):
        pattern = item.get("stimulus", item.get("pattern"))
        if pattern is None:
            raise ValueError("Stimulus dict must include a 'stimulus' (or 'pattern') key.")
        cvar = item.get("stimulus_cvar", item.get("target_cvar", 0))
        scale = float(item.get("projection_scale", item.get("scale", 1.0)))
        weights = to_csr_matrix(item.get("weights"), name="stimulus weights")
        kwargs = {"projection_scale": scale}
        if weights is not None:
            kwargs["weights"] = weights
        subnet.add_stimulus(stimulus=copy.deepcopy(pattern), stimulus_cvar=cvar, **kwargs)
        return

    if isinstance(item, (tuple, list)):
        if len(item) == 1:
            pattern, cvar, scale, weights = item[0], 0, 1.0, None
        elif len(item) == 2:
            pattern, cvar, scale, weights = item[0], item[1], 1.0, None
        elif len(item) == 3:
            pattern, cvar, scale, weights = item[0], item[1], float(item[2]), None
        elif len(item) == 4:
            pattern, cvar, scale, weights = item[0], item[1], float(item[2]), item[3]
        else:
            raise ValueError(
                f"Stimulus tuple must have 1..4 elements (pattern, target_cvar, projection_scale[, weights]), got {len(item)}."
            )
        kwargs = {"projection_scale": scale}
        if weights is not None:
            kwargs["weights"] = to_csr_matrix(weights, name="stimulus weights")
        subnet.add_stimulus(stimulus=copy.deepcopy(pattern), stimulus_cvar=cvar, **kwargs)
        return

    if isinstance(item, SpatioTemporalPattern):
        subnet.add_stimulus(stimulus=copy.deepcopy(item), stimulus_cvar=0, projection_scale=1.0)
        return

    raise TypeError(
        f"Unsupported stimulus entry type {type(item).__name__}; expected Stim, dict, tuple, or SpatioTemporalPattern."
    )


def _is_single_stimulus_tuple(raw_stims):
    """Return True when ``raw_stims`` is a single ``(pattern[, cvar[, scale[, weights]]])`` tuple."""
    if not isinstance(raw_stims, tuple) or not (1 <= len(raw_stims) <= 4):
        return False
    if not isinstance(raw_stims[0], SpatioTemporalPattern):
        return False
    if len(raw_stims) == 1:
        return True
    second = raw_stims[1]
    if isinstance(second, (SpatioTemporalPattern, Stim, dict)):
        return False
    if isinstance(second, tuple) and second and isinstance(second[0], SpatioTemporalPattern):
        return False
    return True


@xai_component(color='rgb(0, 153, 153)')
class MosaicSubnetwork(Component):
    """Build a Mosaic ``Subnetwork`` with a TVB model, integrator, and optional monitors/projections/stimuli."""

    name: InArg[str]
    model: InCompArg[Model]
    scheme: InArg[Integrator]
    nnodes: InArg[int]
    node_indices: InArg[Union[list, numpy.ndarray]]
    monitors: InArg[Union[list, Monitor]]
    projections: InArg[Union[list, IntraProjection]]
    stimuli: InArg[any]
    local_connectivity: InArg[any]
    previous_subnets: InArg[list]

    subnetwork: OutArg[Subnetwork]
    subnets_list: OutArg[list]

    def __init__(self):
        super().__init__()
        self.done = False
        self.next = None
        self.name.value = 'subnet_0'
        self.nnodes.value = None

    def execute(self, ctx) -> None:
        model = self.model.value
        if model is None:
            raise ValueError("MosaicSubnetwork requires a 'model' input.")

        raw_name = self.name.value
        name = 'subnet_0' if raw_name is None else str(raw_name).strip()
        if not name:
            raise ValueError("MosaicSubnetwork 'name' must be non-empty.")

        scheme = self.scheme.value
        if scheme is None:
            scheme = HeunDeterministic(dt=0.1)

        node_indices_raw = self.node_indices.value
        node_indices = None
        if not is_none_like(node_indices_raw):
            parsed_idx = maybe_parse_literal(node_indices_raw)
            if parsed_idx is not None:
                node_indices = coerce_int_cvar_array(parsed_idx, name="node_indices")
                if numpy.any(node_indices < 0):
                    raise ValueError(
                        "MosaicSubnetwork 'node_indices' must contain non-negative integers."
                    )

        raw_nnodes = self.nnodes.value
        if raw_nnodes is None:
            nnodes = int(len(node_indices)) if node_indices is not None else 1
        else:
            if isinstance(raw_nnodes, (bool, numpy.bool_)):
                raise TypeError("MosaicSubnetwork 'nnodes' cannot be a boolean.")
            nnodes = int(raw_nnodes)
            if node_indices is not None and nnodes != len(node_indices):
                raise ValueError(
                    f"MosaicSubnetwork 'nnodes' ({nnodes}) does not match len(node_indices) ({len(node_indices)})."
                )
        if nnodes <= 0:
            raise ValueError(f"MosaicSubnetwork 'nnodes' must be positive, got {nnodes}.")

        sn_kwargs = {
            "name": name,
            "model": copy.deepcopy(model),
            "scheme": copy.deepcopy(scheme),
            "nnodes": nnodes,
        }
        if node_indices is not None:
            sn_kwargs["node_indices"] = node_indices
        if self.local_connectivity.value is not None:
            sn_kwargs["local_connectivity"] = self.local_connectivity.value

        sn = Subnetwork(**sn_kwargs)
        sn.model.configure()

        raw_projs = self.projections.value
        if raw_projs is not None:
            proj_items = [raw_projs] if isinstance(raw_projs, IntraProjection) else list(raw_projs)
            sn_projs = []
            for p in proj_items:
                if not isinstance(p, IntraProjection):
                    raise TypeError(
                        f"MosaicSubnetwork.projections items must be IntraProjection, got {type(p).__name__}."
                    )
                p_eff = copy.deepcopy(p)
                has_pending = (
                    getattr(p_eff, "_pending_source_cvar", None) is not None
                    or getattr(p_eff, "_pending_target_cvar", None) is not None
                )
                if has_pending:
                    _resolve_pending_intra_cvars(p_eff, sn.model)
                sn_projs.append(p_eff)
            sn.projections = sn_projs

        raw_mons = self.monitors.value
        if raw_mons is not None:
            mon_items = [raw_mons] if isinstance(raw_mons, (Monitor, Recorder)) else list(raw_mons)
            for mon in mon_items:
                if isinstance(mon, Recorder):
                    if isinstance(sn.monitors, tuple):
                        sn.monitors = list(sn.monitors)
                    sn.monitors.append(copy.deepcopy(mon))
                elif isinstance(mon, Monitor):
                    sn.add_monitor(copy.deepcopy(mon))
                else:
                    raise TypeError(
                        f"MosaicSubnetwork.monitors items must be Monitor or Recorder, got {type(mon).__name__}."
                    )

        raw_stims = self.stimuli.value
        if raw_stims is not None:
            stim_items = (
                [raw_stims]
                if (
                    isinstance(raw_stims, (Stim, dict, SpatioTemporalPattern))
                    or _is_single_stimulus_tuple(raw_stims)
                )
                else list(raw_stims)
            )
            for stim_item in stim_items:
                _attach_stimulus_item(sn, stim_item)

        sn.configure()
        self.subnetwork.value = sn
        self.subnets_list.value = chain_list(self.previous_subnets.value, sn)
        print_component_summary(sn)
