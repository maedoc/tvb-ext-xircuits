#!/usr/bin/env python3
"""Generate static TypeScript component and library manifests for JupyterLite mode."""

import ast
import json
import os
import pathlib
import sys
from itertools import chain

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
XAI_ROOT = REPO_ROOT / "xai_components"
OUT_DIR = REPO_ROOT / "src" / "lite" / "generated"

EXCLUDED_DIRS = {"xai_storage"}
EXCLUDED_DIR_PREFIXES = ("xai_vbi_",)
EXCLUDED_FILES = {("xai_connectivity", "siibra_connectivity.py")}

DEFAULT_COMPONENTS = [
    {"name": "Get Argument String Name", "returnType": "string", "color": "lightpink"},
    {"name": "Get Argument Integer Name", "returnType": "int", "color": "blue"},
    {"name": "Get Argument Float Name", "returnType": "float", "color": "green"},
    {"name": "Get Argument Boolean Name", "returnType": "boolean", "color": "red"},
    {"name": "Get Argument Secret Name", "returnType": "secret", "color": "black"},
    {"name": "Get Argument Any Name", "returnType": "any", "color": "red"},
    {"name": "Literal String", "returnType": "string", "color": "lightpink"},
    {"name": "Literal Integer", "returnType": "int", "color": "blue"},
    {"name": "Literal Float", "returnType": "float", "color": "green"},
    {"name": "Literal True", "returnType": "boolean", "color": "red"},
    {"name": "Literal False", "returnType": "boolean", "color": "red"},
    {"name": "Literal List", "returnType": "list", "color": "yellow"},
    {"name": "Literal Tuple", "returnType": "tuple", "color": "purple"},
    {"name": "Literal Dict", "returnType": "dict", "color": "orange"},
    {"name": "Literal Secret", "returnType": "secret", "color": "black"},
    {"name": "Literal Chat", "returnType": "chat", "color": "green"},
    {"name": "Literal Numpy Array", "returnType": "numpy.ndarray", "color": "lightgreen"},
]

COLOR_PALETTE = [
    "rgb(192,255,0)",
    "rgb(0,102,204)",
    "rgb(255,153,102)",
    "rgb(255,102,102)",
    "rgb(15,255,255)",
    "rgb(255,204,204)",
    "rgb(153,204,51)",
    "rgb(255,153,0)",
    "rgb(255,204,0)",
    "rgb(204,204,204)",
    "rgb(153,204,204)",
    "rgb(153,0,102)",
    "rgb(102,51,102)",
    "rgb(153,51,204)",
    "rgb(102,102,102)",
    "rgb(255,102,0)",
    "rgb(51,51,51)",
]

GROUP_GENERAL = "GENERAL"
GROUP_ADVANCED = "ADVANCED"


def _read_orig_code(node: ast.AST, lines: list[str]) -> str:
    line_from = node.lineno - 1
    col_from = node.col_offset
    line_to = node.end_lineno - 1
    col_to = node.end_col_offset
    if line_from == line_to:
        return lines[line_from][col_from:col_to]
    start_line = lines[line_from][col_from:]
    between_lines = lines[line_from + 1 : line_to]
    end_line = lines[line_to][:col_to]
    return "\n".join(chain([start_line], between_lines, [end_line]))


def _is_xai_dir(dir_path: pathlib.Path) -> bool:
    if not dir_path.is_dir():
        return False
    name = dir_path.name
    if not name.startswith("xai_"):
        return False
    if name in EXCLUDED_DIRS or any(name.startswith(p) for p in EXCLUDED_DIR_PREFIXES):
        return False
    return any(dir_path.iterdir())


def _is_xai_component_class(node: ast.AST) -> bool:
    if not isinstance(node, ast.ClassDef):
        return False
    for dec in node.decorator_list:
        if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Name) and dec.func.id == "xai_component":
            return True
        if isinstance(dec, ast.Name) and dec.id == "xai_component":
            return True
    return False


def _extract_component(node: ast.ClassDef, rel_path: pathlib.Path, file_lines: list[str]) -> dict:
    keywords = {}
    for dec in node.decorator_list:
        if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Name) and dec.func.id == "xai_component":
            for kw in dec.keywords:
                if kw.arg is not None and isinstance(kw.value, ast.Constant):
                    keywords[kw.arg] = kw.value.value

    cat = rel_path.parent.name
    if cat.startswith("xai_"):
        cat = cat[4:]
    category = cat.upper()

    variables = []
    for stmt in node.body:
        if not isinstance(stmt, ast.AnnAssign) or not isinstance(stmt.target, ast.Name):
            continue
        ann = stmt.annotation
        if isinstance(ann, ast.Name) and ann.id == "BaseComponent":
            variables.append({"name": stmt.target.id, "kind": ann.id})
        elif (
            isinstance(ann, ast.Subscript)
            and isinstance(ann.value, ast.Name)
            and ann.value.id in ("InArg", "InCompArg", "OutArg")
        ):
            variables.append(
                {
                    "name": stmt.target.id,
                    "kind": ann.value.id,
                    "type": _read_orig_code(ann.slice, file_lines),
                }
            )

    docstring = ast.get_docstring(node)
    lineno = [{"lineno": node.lineno, "end_lineno": node.end_lineno}]

    desc_path = XAI_ROOT / rel_path.parent / "arguments" / f"{node.name.lower()}.json"
    description = {}
    if desc_path.is_file():
        description = json.loads(desc_path.read_text(encoding="utf-8"))

    has_widget = any(
        isinstance(b, ast.Name) and b.id in ("ComponentWithWidget", "ComponentWithViewer")
        for b in node.bases
    )

    posix_rel = rel_path.as_posix()
    output = {
        "class": node.name,
        "package_name": "xai_components." + posix_rel[:-3].replace("/", "."),
        "python_path": None,
        "abs_file_path": None,
        "file_path": "xai_components/" + posix_rel,
        "task": node.name,
        "header": GROUP_ADVANCED,
        "category": category,
        "type": "debug",
        "variables": variables,
        "json_description": description,
        "docstring": docstring,
        "lineno": lineno,
        "has_widget": has_widget,
    }
    output.update(keywords)
    return output


def build_components_payload() -> dict:
    components = []
    for c in DEFAULT_COMPONENTS:
        components.append(
            {
                "task": c["name"],
                "header": GROUP_GENERAL,
                "category": GROUP_GENERAL,
                "variables": [],
                "type": c["returnType"],
                "color": c.get("color") or None,
            }
        )

    for dir_path in sorted(XAI_ROOT.iterdir()):
        if not _is_xai_dir(dir_path):
            continue
        for py_file in sorted(dir_path.glob("*.py")):
            if py_file.name.startswith("."):
                continue
            if (dir_path.name, py_file.name) in EXCLUDED_FILES:
                continue
            lines = py_file.read_text(encoding="utf-8").splitlines(keepends=True)
            tree = ast.parse("".join(lines), filename=str(py_file))
            rel = py_file.relative_to(XAI_ROOT)
            for stmt in tree.body:
                if _is_xai_component_class(stmt):
                    components.append(_extract_component(stmt, rel, lines))

    deduped = list({(c["header"], c["task"]): c for c in components}.values())
    for idx, c in enumerate(deduped):
        if c.get("color") is None:
            c["color"] = COLOR_PALETTE[idx % len(COLOR_PALETTE)]

    return {"components": deduped, "error_msg": ""}


def build_library_config_payload() -> dict:
    libraries = []
    for dir_path in sorted(XAI_ROOT.iterdir()):
        if not _is_xai_dir(dir_path):
            continue
        name = dir_path.name
        lib_id = name.replace("xai_", "").replace("xai-", "").upper()
        libraries.append(
            {
                "name": name,
                "library_id": lib_id,
                "repository": "",
                "local_path": f"xai_components/{name}",
                "status": "installed",
            }
        )
    return {"status": "OK", "config": {"libraries": libraries}}


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    comp_payload = build_components_payload()
    lib_payload = build_library_config_payload()

    comp_ts = (
        "/* eslint-disable */\n"
        "// Auto-generated by lite/generate_lite_assets.py. Do not edit manually.\n\n"
        f"export const LITE_COMPONENTS_RESPONSE: any = {json.dumps(comp_payload, indent=2)};\n"
    )
    lib_ts = (
        "/* eslint-disable */\n"
        "// Auto-generated by lite/generate_lite_assets.py. Do not edit manually.\n\n"
        f"export const LITE_LIBRARY_CONFIG_RESPONSE: any = {json.dumps(lib_payload, indent=2)};\n"
    )

    (OUT_DIR / "componentsData.ts").write_text(comp_ts, encoding="utf-8")
    (OUT_DIR / "libraryConfigData.ts").write_text(lib_ts, encoding="utf-8")
    print(f"Wrote {len(comp_payload['components'])} components and {len(lib_payload['config']['libraries'])} libraries to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
