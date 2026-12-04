# -*- coding: utf-8 -*-
#
# "TheVirtualBrain - Widgets" package
#
# (c) 2022-2026, TVB Widgets Team
#

from typing import Union

from tvb.datatypes.connectivity import Connectivity
from tvb.simulator.mosaic import BaseProjection, NetworkSet, Subnetwork

from xai_components.base import Component, InArg, InCompArg, OutArg, xai_component
from xai_components.utils import print_component_summary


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
        else:
            subnets_list = list(raw_subnets)
        if not subnets_list:
            raise ValueError("MosaicNetworkSet requires at least one Subnetwork.")

        raw_projs = self.projections.value
        connectivity = self.connectivity.value

        if connectivity is not None:
            projs_arg = (
                [raw_projs]
                if isinstance(raw_projs, BaseProjection)
                else (list(raw_projs) if isinstance(raw_projs, (list, tuple)) else raw_projs)
            )
            conduction_speed = (
                float(self.conduction_speed.value)
                if self.conduction_speed.value is not None
                else None
            )
            net = NetworkSet.from_connectivity(
                connectivity=connectivity,
                subnetworks=subnets_list,
                projections=projs_arg,
                conduction_speed=conduction_speed,
                intra_coupling=self.intra_coupling.value,
                inter_coupling=self.inter_coupling.value,
            )
        else:
            if raw_projs is None:
                projs_list = []
            elif isinstance(raw_projs, BaseProjection):
                projs_list = [raw_projs]
            else:
                projs_list = list(raw_projs)

            for sn in subnets_list:
                sn.configure()
            net = NetworkSet(subnets=subnets_list, projections=projs_list)
            net.configure()

        self.network_set.value = net
        self.sweep_params.value = _flatten_sweep_params(net.available_sweep_params())
        print_component_summary(net)
