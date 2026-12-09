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
import math
import os
import re
import matplotlib
import numpy as np
import pytest

import generate_description_files
from tvbextxircuits.compiler.compiler import compile as xircuits_compile
from tvbextxircuits.handlers import json_parser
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


def _estimate_node_bbox(node):
    """Estimate rendered (x, y, width, height) of a Xircuits node on the canvas."""
    x = float(node.get("x", 0.0))
    y = float(node.get("y", 0.0))
    name = node.get("name", "")
    ports = node.get("ports", [])
    in_ports = [p for p in ports if p.get("in")]
    out_ports = [p for p in ports if not p.get("in")]
    is_literal = name.startswith("Literal ") or name.startswith("Argument ")
    is_start_finish = name in ("Start", "Finish")

    if is_start_finish:
        return (x, y, max(100.0, len(name) * 7.5 + 65.0), 56.0)

    def _port_metrics(port):
        txt = str(port.get("label", "")).replace("\u25b6", "").strip()
        if not txt:
            return (1, 20.0)
        wrapped_lines = 0
        max_chars = 0
        for line in txt.split("\n"):
            length = len(line)
            if length == 0:
                wrapped_lines += 1
            else:
                wrapped_lines += max(1, math.ceil(length / 40.0))
                max_chars = max(max_chars, min(length, 40))
        return (wrapped_lines, max_chars * 7.2 + 32.0)

    if is_literal:
        total_lines = 0
        max_pw = 0.0
        for port in out_ports:
            nl, pw = _port_metrics(port)
            total_lines += nl
            max_pw = max(max_pw, pw)
        title_w = len(name) * 7.5 + 24.0
        w = max(title_w, max_pw, 100.0)
        h = 30.0 + max(1, total_lines) * 16.0 + max(1, len(out_ports)) * 8.0
        return (x, y, w, h)

    in_w = 0.0
    in_h = 0.0
    for port in in_ports:
        nl, pw = _port_metrics(port)
        in_w = max(in_w, pw)
        in_h += max(21.0, nl * 16.0 + 5.0)

    out_w = 0.0
    out_h = 0.0
    for port in out_ports:
        nl, pw = _port_metrics(port)
        out_w = max(out_w, pw)
        out_h += max(21.0, nl * 16.0 + 5.0)

    title_w = len(name) * 7.5 + 84.0
    w = max(title_w, in_w + out_w + 24.0, 160.0)
    h = 32.0 + max(in_h, out_h, 22.0) + 8.0
    return (x, y, w, h)


def test_components_parser_metadata_and_generate_description_preserves_curated_jsons(monkeypatch, tmp_path):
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

    # Running generate_description_files across these components must skip/preserve curated JSONs.
    # Redirect any writes into tmp_path and spy on save_json_description so a skip-logic
    # regression fails immediately without mutating tracked workspace files.
    subset = list(parsed_by_class.values())
    monkeypatch.setattr(
        ComponentsParser,
        "get_components",
        lambda self: {"components": subset, "error_msg": ""},
    )
    orig_save_json_description = json_parser.save_json_description
    unexpected_writes = []

    def _guarded_save_json_description(class_path, output_path):
        redirected_path = tmp_path / os.path.basename(output_path)
        orig_save_json_description(class_path, str(redirected_path))
        unexpected_writes.append((class_path, output_path))

    monkeypatch.setattr(json_parser, "save_json_description", _guarded_save_json_description)
    generate_description_files.main()

    assert not unexpected_writes, (
        f"generate_description_files unexpectedly wrote curated JSONs: {unexpected_writes}"
    )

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

    # Verify every component port, lineNo, docs, and InCompArg connection matches parser metadata
    incoming_links_by_port = {}
    for link in links.values():
        incoming_links_by_port.setdefault(link["targetPort"], []).append(link)

    port_lookup = {}
    for node in nodes.values():
        cls_name = node["name"]
        for port in node["ports"]:
            port_lookup[port["id"]] = (node, port)
        if node["extras"].get("path") and cls_name in by_class:
            meta = by_class[cls_name]
            assert node["extras"].get("lineNo") == meta["lineno"], (
                f"{workflow_name}: stale lineNo for {cls_name}: "
                f"{node['extras'].get('lineNo')!r} != {meta['lineno']!r}"
            )
            json_desc = meta.get("json_description") or {}
            comp_path = node["extras"].get("path", "")
            if json_desc and comp_path.startswith(
                (
                    "xai_components/xai_tvb_mosaic/",
                    "xai_components/xai_tvb_sbi/",
                    "xai_components/xai_storage/",
                )
            ):
                assert node["extras"].get("description") == json_desc.get("description"), (
                    f"{workflow_name}: stale description for {cls_name}"
                )
                assert node["extras"].get("argumentDescriptions") == json_desc.get("arguments"), (
                    f"{workflow_name}: stale argumentDescriptions for {cls_name}"
                )

            expected_vars = {v["name"]: v for v in meta["variables"]}
            node_ports_by_var = {}
            for port in node["ports"]:
                vname = port["varName"]
                if vname == "▶":
                    continue
                node_ports_by_var[vname] = port
                assert vname in expected_vars, f"{workflow_name}: unknown port {cls_name}.{vname}"
                vinfo = expected_vars[vname]
                exp_dtype = _frontend_remap_type(vinfo.get("type") or "any")
                assert port["dataType"] == exp_dtype, (
                    f"{workflow_name}: {cls_name}.{vname} dataType {port['dataType']!r} != {exp_dtype!r}"
                )
                exp_prefix = "parameter-out-" if vinfo["kind"] == "OutArg" else "parameter-"
                assert port["name"] == f"{exp_prefix}{exp_dtype}-{vname}"

            for vname, vinfo in expected_vars.items():
                if vinfo["kind"] == "InCompArg":
                    assert vname in node_ports_by_var, (
                        f"{workflow_name}: missing compulsory InCompArg port {cls_name}.{vname}"
                    )
                    comp_port_id = node_ports_by_var[vname]["id"]
                    assert incoming_links_by_port.get(comp_port_id), (
                        f"{workflow_name}: unconnected compulsory InCompArg port {cls_name}.{vname}"
                    )

    # Verify every parameter-link passes CustomPortModel.isTypeCompatible
    for link in links.values():
        if link["type"] == "parameter-link":
            _, src_port = port_lookup[link["sourcePort"]]
            _, tgt_port = port_lookup[link["targetPort"]]
            assert _is_frontend_type_compatible(src_port["dataType"], tgt_port["dataType"]), (
                f"{workflow_name}: incompatible parameter link "
                f"{src_port['varName']}:{src_port['dataType']} -> {tgt_port['varName']}:{tgt_port['dataType']}"
            )

    # Verify all non-literal, non-Start/Finish component nodes are reachable along Start -> ... -> Finish
    start_ids = [nid for nid, n in nodes.items() if n.get("name") == "Start"]
    finish_ids = [nid for nid, n in nodes.items() if n.get("name") == "Finish"]
    assert len(start_ids) == 1 and len(finish_ids) == 1, (
        f"{workflow_name}: expected single Start and Finish node, got {len(start_ids)} and {len(finish_ids)}"
    )
    flow_adj = {}
    for link in links.values():
        if link["type"] == "triangle-link":
            flow_adj.setdefault(link["source"], []).append(link["target"])
    reachable = set()
    stack = [start_ids[0]]
    while stack:
        curr = stack.pop()
        if curr in reachable:
            continue
        reachable.add(curr)
        stack.extend(flow_adj.get(curr, ()))
    assert finish_ids[0] in reachable, f"{workflow_name}: Finish is not reachable from Start"
    component_ids = {
        nid
        for nid, n in nodes.items()
        if n.get("name") not in ("Start", "Finish")
        and not n.get("name", "").startswith(("Literal ", "Argument "))
    }
    unreachable = component_ids - reachable
    assert not unreachable, (
        f"{workflow_name}: unreachable component nodes: {[nodes[nid]['name'] for nid in unreachable]}"
    )

    # Verify no two nodes have overlapping estimated bounding boxes on the workflow canvas
    node_items = list(nodes.values())
    bboxes = [_estimate_node_bbox(n) for n in node_items]
    for i in range(len(node_items)):
        n1 = node_items[i]
        x1, y1, w1, h1 = bboxes[i]
        for j in range(i + 1, len(node_items)):
            n2 = node_items[j]
            x2, y2, w2, h2 = bboxes[j]
            overlaps_x = x1 < (x2 + w2) and x2 < (x1 + w1)
            overlaps_y = y1 < (y2 + h2) and y2 < (y1 + h1)
            assert not (overlaps_x and overlaps_y), (
                f"{workflow_name}: overlapping bounding boxes "
                f"{n1.get('name')}@({x1:.0f},{y1:.0f},{w1:.0f}x{h1:.0f}) "
                f"and {n2.get('name')}@({x2:.0f},{y2:.0f},{w2:.0f}x{h2:.0f})"
            )

    out_py = tmp_path / f"{workflow_name}.py"
    xircuits_compile(xircuits_path, str(out_py))
    assert out_py.is_file()

    spec = importlib.util.spec_from_file_location(f"test_wf_{workflow_name}", str(out_py))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    run_args = Namespace(is_hpc_launch=False, xircuits_filename=workflow_name)

    if workflow_name == "MosaicSimulation":
        from xai_components.xai_tvb_mosaic.simulator import MosaicSimulator

        flow = mod.MosaicSimulation()
        flow.next = None
        flow.do({"args": run_args})
        sim_comp = next(v for v in vars(flow).values() if isinstance(v, MosaicSimulator))
        assert len(sim_comp.results.value) == 1
        t_out, d_out = sim_comp.results.value[0]
        assert len(t_out) > 0 and d_out.shape[0] > 0
        assert len(sim_comp.time_series_list.value) == 1
        assert sim_comp.time_series_list.value[0].data.shape[0] > 0
    elif workflow_name == "MosaicSBI_Montbrio":
        from tvb.datatypes.inference import (
            AmortizedPosterior,
            PosteriorCalibrationReport,
            PosteriorResult,
            SimulationBank,
        )

        mod.main(run_args)
        out_dir = tmp_path / "output" / f"output_{workflow_name}"
        bank_path = out_dir / "simulation_bank.npz"
        post_path = out_dir / "amortized_posterior.npz"
        report_path = out_dir / "calibration_report.npz"
        result_path = out_dir / "posterior_result.npz"
        for expected_path in (bank_path, post_path, report_path, result_path):
            assert expected_path.is_file()

        bank = SimulationBank.from_file(str(bank_path))
        assert bank.n_valid > 0
        assert bank.param_names and len(bank.param_names) > 0

        post = AmortizedPosterior.from_file(str(post_path))
        assert post.param_names and len(post.param_names) > 0

        report = PosteriorCalibrationReport.from_file(str(report_path))
        assert report.n_calibration > 0
        assert report.param_names and len(report.param_names) > 0

        res = PosteriorResult.from_file(str(result_path))
        assert res.samples is not None and res.samples.shape[0] > 0
        assert np.all(np.isfinite(res.samples))
        assert res.param_names and len(res.param_names) > 0
    elif workflow_name == "MosaicSBI_WholeBrainBOLD":
        from tvb.datatypes.inference import AmortizedPosterior, PosteriorResult

        mod.main(run_args)
        out_dir = tmp_path / "output" / f"output_{workflow_name}"
        post_path = out_dir / "amortized_posterior.npz"
        result_path = out_dir / "posterior_result.npz"
        for expected_path in (post_path, result_path):
            assert expected_path.is_file()

        post = AmortizedPosterior.from_file(str(post_path))
        assert post.param_names and len(post.param_names) > 0

        res = PosteriorResult.from_file(str(result_path))
        assert res.samples is not None and res.samples.shape[0] > 0
        assert np.all(np.isfinite(res.samples))
        assert res.param_names and len(res.param_names) > 0
