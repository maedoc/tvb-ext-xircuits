# -*- coding: utf-8 -*-
#
# "TheVirtualBrain - Widgets" package
#
# (c) 2022-2026, TVB Widgets Team
#

from argparse import Namespace
import hashlib
import importlib.util
import json
import os
import re
import matplotlib
import pytest

import generate_description_files
from tvbextxircuits.compiler.compiler import compile as xircuits_compile
from tvbextxircuits.handlers.component_parser import ComponentsParser

matplotlib.use("Agg")

_TYPE_COMPAT_MAP = {
    "secret": {"string", "integer", "float"},
    "string": {"secret"},
    "integer": {"secret"},
    "float": {"secret"},
    "chat": {"list"},
    "list": {"chat"},
}
_COMMON_TYPES = {"str": "string", "bool": "boolean", "int": "integer"}


def _frontend_remap_type(raw_type):
    remappings = {"bool": "boolean", "str": "string"}
    t = remappings.get(raw_type, raw_type)
    if t and "," in t:
        for src_k, dst_v in remappings.items():
            t = t.replace(src_k, dst_v, 1)
    else:
        t = remappings.get(t, t)
    return t


def _parse_union_type(t):
    m = re.match(r"^Union\[(.*)\]$", t or "")
    if m:
        return [part.strip() for part in re.split(r"[|,]", m.group(1))]
    return [t]


def _is_frontend_type_compatible(source_data_type, target_data_type):
    src_types = [_COMMON_TYPES.get(x, x) for x in _parse_union_type(source_data_type)]
    tgt_types = [_COMMON_TYPES.get(x, x) for x in _parse_union_type(target_data_type)]
    for s in src_types:
        for t in tgt_types:
            if s == t or s == "any" or t == "any":
                return True
            if t in _TYPE_COMPAT_MAP.get(s, set()):
                return True
    return False


def test_components_parser_metadata_and_generate_description_preserves_curated_jsons(monkeypatch):
    res = ComponentsParser().get_components()
    assert res["error_msg"] == ""

    mosaic_classes = {
        "MosaicSubnetwork",
        "MosaicIntraProjection",
        "MosaicInterProjection",
        "MosaicNetworkSet",
        "MosaicSimulator",
        "MosaicSweep",
    }
    sbi_classes = {
        "UniformPrior",
        "GammaPrior",
        "LogNormalPrior",
        "NormalPrior",
        "ProductPriorConfig",
        "FeaturePipelineConfig",
        "OnlineSimulationBank",
        "TrainPosteriorCDE",
        "CalibratePosterior",
        "InferPosterior",
    }
    storage_classes = {"StoreResultsToDrive", "StoreResultsToBucket"}

    parsed_by_class = {
        c["class"]: c for c in res["components"] if c.get("class") in (mosaic_classes | sbi_classes | storage_classes)
    }
    assert set(parsed_by_class.keys()) == (mosaic_classes | sbi_classes | storage_classes)

    json_hashes_before = {}
    for cls_name, meta in parsed_by_class.items():
        desc = meta.get("json_description")
        assert isinstance(desc, dict) and desc.get("description"), f"Missing description for {cls_name}"
        all_ports = {v["name"] for v in meta["variables"] if v["kind"] in ("InArg", "InCompArg", "OutArg")}
        doc_args = set((desc.get("arguments") or {}).keys())
        assert all_ports == doc_args, f"Port/doc mismatch for {cls_name}: {all_ports ^ doc_args}"

        if cls_name in (mosaic_classes | sbi_classes):
            for v in meta["variables"]:
                assert "object" not in (v.get("type") or ""), (
                    f"{cls_name}.{v['name']} uses unmapped 'object' annotation: {v.get('type')!r}"
                )

        pkg_parts = meta["package_name"].split(".")[:-1]
        json_path = os.path.join(*pkg_parts, "arguments", f"{cls_name.lower()}.json")
        assert os.path.isfile(json_path), f"Expected argument JSON at {json_path}"
        with open(json_path, "rb") as fh:
            json_hashes_before[json_path] = hashlib.sha256(fh.read()).hexdigest()

    # Running generate_description_files across these components must skip/preserve curated JSONs
    subset = list(parsed_by_class.values())
    monkeypatch.setattr(
        ComponentsParser,
        "get_components",
        lambda self: {"components": subset, "error_msg": ""},
    )
    generate_description_files.main()

    for json_path, digest in json_hashes_before.items():
        with open(json_path, "rb") as fh:
            assert hashlib.sha256(fh.read()).hexdigest() == digest


@pytest.mark.parametrize(
    "workflow_name",
    [
        "MosaicSimulation",
        "MosaicSBI_Montbrio",
        "MosaicSBI_WholeBrainBOLD",
    ],
)
def test_example_xircuits_workflows_frontend_compatible_compile_and_execute(workflow_name, tmp_path, monkeypatch):
    monkeypatch.setattr("tvbextxircuits.utils.get_base_dir_web", lambda: str(tmp_path))

    res = ComponentsParser().get_components()
    by_class = {c["class"]: c for c in res["components"] if c.get("class")}

    xircuits_path = os.path.join("examples", f"{workflow_name}.xircuits")
    assert os.path.isfile(xircuits_path)
    with open(xircuits_path, "r", encoding="utf-8") as fh:
        workflow_json = json.load(fh)
    assert "layers" in workflow_json

    nodes = [l["models"] for l in workflow_json["layers"] if l["type"] == "diagram-nodes"][0]
    links = [l["models"] for l in workflow_json["layers"] if l["type"] == "diagram-links"][0]

    # Verify every component port matches AdvanceComponentLib.tsx remapping
    port_lookup = {}
    for node in nodes.values():
        cls_name = node["name"]
        for port in node["ports"]:
            port_lookup[port["id"]] = (node, port)
        if node["extras"].get("path") and cls_name in by_class:
            expected_vars = {v["name"]: v for v in by_class[cls_name]["variables"]}
            for port in node["ports"]:
                vname = port["varName"]
                if vname == "▶":
                    continue
                assert vname in expected_vars, f"{workflow_name}: unknown port {cls_name}.{vname}"
                vinfo = expected_vars[vname]
                exp_dtype = _frontend_remap_type(vinfo.get("type") or "any")
                assert port["dataType"] == exp_dtype, (
                    f"{workflow_name}: {cls_name}.{vname} dataType {port['dataType']!r} != {exp_dtype!r}"
                )
                exp_prefix = "parameter-out-" if vinfo["kind"] == "OutArg" else "parameter-"
                assert port["name"] == f"{exp_prefix}{exp_dtype}-{vname}"

    # Verify every parameter-link passes CustomPortModel.isTypeCompatible
    for link in links.values():
        if link["type"] == "parameter-link":
            _, src_port = port_lookup[link["sourcePort"]]
            _, tgt_port = port_lookup[link["targetPort"]]
            assert _is_frontend_type_compatible(src_port["dataType"], tgt_port["dataType"]), (
                f"{workflow_name}: incompatible parameter link "
                f"{src_port['varName']}:{src_port['dataType']} -> {tgt_port['varName']}:{tgt_port['dataType']}"
            )

    # Verify no two nodes share overlapping coordinates in the workflow canvas
    node_items = list(nodes.values())
    for i in range(len(node_items)):
        n1 = node_items[i]
        for j in range(i + 1, len(node_items)):
            n2 = node_items[j]
            dx = abs(float(n1.get("x", 0.0)) - float(n2.get("x", 0.0)))
            dy = abs(float(n1.get("y", 0.0)) - float(n2.get("y", 0.0)))
            assert not (dx < 90.0 and dy < 40.0), (
                f"{workflow_name}: overlapping nodes {n1.get('name')}@({n1.get('x')},{n1.get('y')}) "
                f"and {n2.get('name')}@({n2.get('x')},{n2.get('y')})"
            )

    out_py = tmp_path / f"{workflow_name}.py"
    xircuits_compile(xircuits_path, str(out_py))
    assert out_py.is_file()

    spec = importlib.util.spec_from_file_location(f"test_wf_{workflow_name}", str(out_py))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(Namespace(is_hpc_launch=False, xircuits_filename=workflow_name))

    if workflow_name == "MosaicSimulation":
        from xai_components.xai_tvb_mosaic.simulator import MosaicSimulator

        flow = mod.MosaicSimulation()
        flow.next = None
        flow.do({"args": Namespace(is_hpc_launch=False, xircuits_filename=workflow_name)})
        sim_comp = next(v for v in vars(flow).values() if isinstance(v, MosaicSimulator))
        assert len(sim_comp.results.value) == 1
        t_out, d_out = sim_comp.results.value[0]
        assert len(t_out) > 0 and d_out.shape[0] > 0
        assert len(sim_comp.time_series_list.value) == 1
        assert sim_comp.time_series_list.value[0].data.shape[0] > 0
    elif workflow_name == "MosaicSBI_Montbrio":
        out_dir = tmp_path / "output" / f"output_{workflow_name}"
        for expected in (
            "simulation_bank.npz",
            "amortized_posterior.npz",
            "calibration_report.npz",
            "posterior_result.npz",
        ):
            assert (out_dir / expected).is_file()
    elif workflow_name == "MosaicSBI_WholeBrainBOLD":
        out_dir = tmp_path / "output" / f"output_{workflow_name}"
        for expected in ("amortized_posterior.npz", "posterior_result.npz"):
            assert (out_dir / expected).is_file()
