# -*- coding: utf-8 -*-
#
# "TheVirtualBrain - Widgets" package
#
# (c) 2022-2026, TVB Widgets Team
#

import copy
from typing import Union

from tvb.datatypes.connectivity import Connectivity
from tvb.simulator.mosaic import BaseProjection, NetworkSet, Subnetwork

from xai_components.base import Component, InArg, InCompArg, OutArg, xai_component
from xai_components.logger.builder import get_logger
from xai_components.utils import print_component_summary

LOGGER = get_logger(__name__)


def _flatten_sweep_params(avail_dict):
    """Flatten ``NetworkSet.available_sweep_params()`` dict into a deterministic list of keys."""
    flat = []
    seen = set()
    for category in ("coupling", "projection", "model", "stimulus", "noise"):
        for key in avail_dict.get(category, ()):
            if key not in seen:
                seen.add(key)
                flat.append(key)
    for category, keys in avail_dict.items():
        if category in ("coupling", "projection", "model", "stimulus", "noise"):
            continue
        for key in keys:
            if key not in seen:
                seen.add(key)
                flat.append(key)
    return flat


@xai_component(color='rgb(0, 153, 153)')
class MosaicNetworkSet(Component):
    """Assemble a configured Mosaic ``NetworkSet`` manually or from a TVB ``Connectivity``."""

    subnets: InCompArg[Union[list, Subnetwork]]
    projections: InArg[any]
    connectivity: InArg[Connectivity]
    conduction_speed: InArg[float]
    intra_coupling: InArg[any]
    inter_coupling: InArg[any]

    network_set: OutArg[NetworkSet]
    sweep_params: OutArg[list]

    def __init__(self):
        super().__init__()
        self.done = False
        self.next = None

    def execute(self, ctx) -> None:
        raw_subnets = self.subnets.value
        if raw_subnets is None:
            raise ValueError("MosaicNetworkSet requires 'subnets'.")
        if isinstance(raw_subnets, (Subnetwork, dict)):
            subnets_list = [raw_subnets]
        elif isinstance(raw_subnets, (str, bytes)):
            raise TypeError(
                f"MosaicNetworkSet 'subnets' must be a Subnetwork or sequence of Subnetworks, got {type(raw_subnets).__name__}."
            )
        else:
            subnets_list = list(raw_subnets)
        if not subnets_list:
            raise ValueError("MosaicNetworkSet requires at least one Subnetwork.")

        raw_projs = self.projections.value
        connectivity = self.connectivity.value

        if connectivity is not None:
            if (
                getattr(connectivity, "number_of_regions", None) in (None, 0)
                and hasattr(connectivity, "configure")
            ):
                connectivity.configure()
            projs_arg = (
                [raw_projs]
                if isinstance(raw_projs, BaseProjection)
                else (list(raw_projs) if isinstance(raw_projs, (list, tuple)) else raw_projs)
            )
            subnets_copy, projs_copy = copy.deepcopy((subnets_list, projs_arg))
            conduction_speed = (
                float(self.conduction_speed.value)
                if self.conduction_speed.value is not None
                else None
            )
            intra_coupling = (
                copy.deepcopy(self.intra_coupling.value)
                if self.intra_coupling.value is not None
                else None
            )
            inter_coupling = (
                copy.deepcopy(self.inter_coupling.value)
                if self.inter_coupling.value is not None
                else None
            )
            net = NetworkSet.from_connectivity(
                connectivity=connectivity,
                subnetworks=subnets_copy,
                projections=projs_copy,
                conduction_speed=conduction_speed,
                intra_coupling=intra_coupling,
                inter_coupling=inter_coupling,
            )
        else:
            for sn in subnets_list:
                if not isinstance(sn, Subnetwork):
                    raise TypeError(
                        f"MosaicNetworkSet without 'connectivity' requires Subnetwork instances, got {type(sn).__name__}."
                    )
            if raw_projs is None:
                projs_list = []
            elif isinstance(raw_projs, BaseProjection):
                projs_list = [raw_projs]
            elif isinstance(raw_projs, (dict, str, bytes)):
                raise TypeError(
                    f"MosaicNetworkSet 'projections' must be a BaseProjection or sequence of projections, got {type(raw_projs).__name__}."
                )
            else:
                projs_list = list(raw_projs)

            ignored_opts = [
                opt_name
                for opt_name, opt_val in (
                    ("conduction_speed", self.conduction_speed.value),
                    ("intra_coupling", self.intra_coupling.value),
                    ("inter_coupling", self.inter_coupling.value),
                )
                if opt_val is not None
            ]
            if ignored_opts:
                LOGGER.warning(
                    "MosaicNetworkSet: %s ignored when 'connectivity' is not provided.",
                    ", ".join(ignored_opts),
                )

            subnets_copy, projs_copy = copy.deepcopy((subnets_list, projs_list))
            for sn in subnets_copy:
                sn.configure()
            net = NetworkSet(subnets=subnets_copy, projections=projs_copy)
            net.configure()

        self.network_set.value = net
        self.sweep_params.value = _flatten_sweep_params(net.available_sweep_params())
        print_component_summary(net)
