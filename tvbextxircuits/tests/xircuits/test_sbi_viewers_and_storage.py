# -*- coding: utf-8 -*-
#
# "TheVirtualBrain - Widgets" package
#
# (c) 2022-2026, TVB Widgets Team
#

import json
from argparse import Namespace
import os
import sys
import matplotlib
import matplotlib.pyplot as plt
import nbformat
import numpy as np
import pytest
import scipy.sparse as sp

from tvb.datatypes.inference import (
    AmortizedPosterior,
    PosteriorCalibrationReport,
    PosteriorResult,
    SimulationBank,
)
from tvb.datatypes.time_series import TimeSeries
from tvb.inference import (
    BoxUniform,
    FeaturePipeline,
    NPE,
    ProductPrior,
    evaluate_calibration,
    infer_posterior,
    sample_prior_predictive,
)
from tvb.simulator.integrators import HeunDeterministic
from tvb.simulator.models import MontbrioPazoRoxin
from tvb.simulator.mosaic import InterProjection, IntraProjection, NetworkSet, Subnetwork

from tvbextxircuits import nb_generator
from tvbextxircuits.nb_generator import NotebookFactory, determine_component_class
from xai_components.xai_storage import store_results
from xai_components.xai_storage.store_results import (
    StoreFactory,
    StoreResultsToBucket,
    StoreResultsToDrive,
)
from xai_components.xai_tvb_sbi._common import resolve_sbi_output_dir

matplotlib.use("Agg")


def _toy_sim(theta, seed=0):
    rng = np.random.default_rng(int(seed))
    theta = np.asarray(theta, dtype=np.float64).ravel()
    t = np.linspace(0.0, 40.0, 25, dtype=np.float64)
    a, b = float(theta[0]), float(theta[1])
    sig = a * np.sin(0.2 * t) + 0.1 * b * t / 40.0 + 0.02 * rng.standard_normal(t.size)
    return sig[:, None, None, None]


def _make_sbi_artifacts(artifact_dir):
    prior = ProductPrior(
        [BoxUniform([0.2], [2.0]), BoxUniform([-1.0], [1.0])],
        names=["theta_a", "theta_b"],
    )
    fpipe = FeaturePipeline(["mean", "std", "var"])
    bank = sample_prior_predictive(
        _toy_sim, prior, feature_pipeline=fpipe, n_sims=24, seed=42
    )
    npe = NPE(estimator="MAF", ensemble_size=2, backend="auto")
    npe.fit(prior, bank.theta, bank.features, n_epochs=6, batch_size=8, patience=4, seed=42)
    post = npe.to_datatype(
        param_names=bank.param_names,
        feature_names=bank.feature_names,
        feature_config=bank.feature_config,
    )
    report = evaluate_calibration(
        post,
        prior,
        bank.theta[:8],
        bank.features[:8],
        n_posterior_samples=48,
        levels=[0.5, 0.9],
        seed=42,
    )
    result = infer_posterior(
        post,
        bank.features[0],
        n_samples=120,
        compute_active_subspace=True,
        seed=0,
    )
    true_theta = np.asarray(bank.theta[0], dtype=np.float64)

    os.makedirs(artifact_dir, exist_ok=True)
    bank.save(os.path.join(artifact_dir, "simulation_bank.npz"))
    post.save(os.path.join(artifact_dir, "amortized_posterior.npz"))
    report.save(os.path.join(artifact_dir, "calibration_report.npz"))
    result.save(os.path.join(artifact_dir, "posterior_result.npz"))
    np.save(os.path.join(artifact_dir, "true_theta.npy"), true_theta)
    return bank, post, report, result, true_theta


def _exec_notebook_cells(nb, capsys=None, expect_plots=True, expect_found=True):
    code_cells = [c["source"] for c in nb.cells if c["cell_type"] == "code"]
    assert len(code_cells) >= 1
    ns = {}
    if capsys is not None:
        capsys.readouterr()
    plt.close("all")
    for code in code_cells:
        assert "import torch" not in code
        assert "from torch" not in code
        assert "import sbi" not in code
        assert "from sbi" not in code
        exec(compile(code, "<viewer_cell>", "exec"), ns, ns)
    captured_out = ""
    if capsys is not None:
        captured = capsys.readouterr()
        captured_out = captured.out
        if expect_found:
            assert "not found" not in captured.out.lower()
            assert "not found" not in captured.err.lower()
    if expect_plots:
        assert len(plt.get_fignums()) >= 1
    plt.close("all")
    return captured_out


def test_clean_component_path_and_legacy_viewer_dispatch(tmp_path, monkeypatch):
    monkeypatch.setattr(nb_generator, "NOTEBOOKS_DIR", str(tmp_path / "nbs"))
    monkeypatch.setattr("tvbextxircuits.utils.get_base_dir_web", lambda: str(tmp_path))

    # Relative, backslash, and absolute paths + invalid inputs
    rel_cls = determine_component_class(
        "OnlineSimulationBank", "xai_components/xai_tvb_sbi/inference_components.py"
    )
    abs_path = os.path.abspath("xai_components/xai_tvb_sbi/inference_components.py")
    abs_cls = determine_component_class("InferPosterior", abs_path)
    win_cls = determine_component_class(
        "CalibratePosterior", r"C:\work\xai_components\xai_tvb_sbi\inference_components.py"
    )
    assert rel_cls is not None and rel_cls.__name__ == "OnlineSimulationBank"
    assert abs_cls is not None and abs_cls.__name__ == "InferPosterior"
    assert win_cls is not None and win_cls.__name__ == "CalibratePosterior"

    assert determine_component_class("OnlineSimulationBank", "") is None
    assert determine_component_class("OnlineSimulationBank", None) is None
    assert determine_component_class("OnlineSimulationBank", "x") is None

    factory = NotebookFactory()
    ts_nb = factory.get_notebook_for_component(
        "StoreResultsToDrive",
        "s1",
        "xai_components/xai_storage/store_results.py",
        {},
        "xid",
        "flow.xircuits",
    )
    assert "TimeSeriesBrowser()" in ts_nb.cells[2]["source"]

    pp_nb = factory.get_notebook_for_component(
        "ReducedWongWang",
        "m1",
        "xai_components/xai_tvb_models/wong_wang.py",
        {},
        "xid",
        "flow.xircuits",
    )
    assert "PhasePlaneWidget" in pp_nb.cells[2]["source"]

    vbi_nb = factory.get_notebook_for_component(
        "SamplePosterior",
        "v1",
        "xai_components/xai_vbi_sample_posterior/sample_posterior.py",
        {},
        "xid",
        "flow.xircuits",
    )
    assert "from sbi.analysis import pairplot" in vbi_nb.cells[2]["source"]


def test_sbi_notebook_viewers_execute_against_real_and_partial_artifacts(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(nb_generator, "NOTEBOOKS_DIR", str(tmp_path / "nb_cache"))
    monkeypatch.setattr("tvbextxircuits.utils.get_base_dir_web", lambda: str(tmp_path))

    # Path parity between resolve_sbi_output_dir and NotebookFactory default path resolution
    ctx_with_ext = {"args": Namespace(is_hpc_launch=False, xircuits_filename="demo-sbi.xircuits")}
    expected_dir = resolve_sbi_output_dir(None, ctx_with_ext)
    assert expected_dir == str(tmp_path / "output" / "output_demo_sbi")
    _make_sbi_artifacts(expected_dir)

    factory = NotebookFactory()
    comp_specs = [
        ("OnlineSimulationBank", "b1", {}),
        ("TrainPosteriorCDE", "t1", {}),
        ("CalibratePosterior", "c1", {}),
        ("InferPosterior", "i1", {}),
    ]
    for cls_name, cid, inputs in comp_specs:
        nb = factory.get_notebook_for_component(
            cls_name,
            cid,
            "xai_components/xai_tvb_sbi/inference_components.py",
            inputs,
            "xid",
            "demo-sbi.xircuits",
        )
        assert isinstance(nb, nbformat.NotebookNode)
        nbformat.validate(nb)
        assert expected_dir in nb.cells[-1]["source"]
        _exec_notebook_cells(nb, capsys=capsys, expect_plots=True, expect_found=True)

    # Literal quoted output_dir input and partial / missing / edge-case artifacts
    partial_dir = tmp_path / "partial_dir"
    partial_dir.mkdir()
    # 1) discard_invalid=True partial bank (n_sims > n_valid while rows only hold n_valid entries)
    partial_bank = SimulationBank(
        theta=np.random.default_rng(2).normal(size=(8, 2)),
        features=np.random.default_rng(3).normal(size=(8, 3)),
        valid_mask=np.ones(8, dtype=bool),
        n_sims=12,
        n_valid=8,
    )
    partial_bank.save(str(partial_dir / "simulation_bank.npz"))

    # 2) report with sbc_ranks=None
    rankless_report = PosteriorCalibrationReport(
        param_names=["p0", "p1"],
        sbc_ranks=None,
        coverage_levels=np.array([0.5, 0.9]),
        central_coverage=np.array([[0.5, 0.5], [0.9, 0.9]]),
        hpd_coverage=np.array([0.5, 0.9]),
        n_calibration=0,
        n_posterior_samples=0,
    )
    rankless_report.save(str(partial_dir / "calibration_report.npz"))

    # 3) PosteriorResult containing NaN rows and empty active subspace, no true_theta.npy
    nan_samples = np.random.default_rng(1).normal(size=(25, 2))
    nan_samples[0, :] = np.nan
    nan_res = PosteriorResult(
        param_names=["p0", "p1"],
        samples=nan_samples,
        posterior_mean=np.zeros(2),
        posterior_std=np.ones(2),
        map_estimate=np.zeros(2),
        active_eigenvalues=np.empty(0),
        active_eigenvectors=np.empty((0, 0)),
    )
    nan_res.save(str(partial_dir / "posterior_result.npz"))

    quoted_inputs = {"output_dir": f'"{partial_dir}"'}
    for cls_name, cid, expect_plots, expect_found in [
        ("OnlineSimulationBank", "b2", True, True),
        ("TrainPosteriorCDE", "t2", False, False),  # missing amortized_posterior.npz handled gracefully
        ("CalibratePosterior", "c2", False, True),  # sbc_ranks=None handled gracefully
        ("InferPosterior", "i2", True, True),  # NaN rows filtered, missing true_theta.npy + empty eigvals
    ]:
        nb = factory.get_notebook_for_component(
            cls_name,
            cid,
            "xai_components/xai_tvb_sbi/inference_components.py",
            quoted_inputs,
            "xid",
            "ignored.xircuits",
        )
        assert str(partial_dir) in nb.cells[-1]["source"]
        _exec_notebook_cells(nb, capsys=capsys, expect_plots=expect_plots, expect_found=expect_found)

    # All-empty SimulationBank and all-NaN PosteriorResult also handled gracefully
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    SimulationBank(
        theta=np.empty((0, 2)),
        features=np.empty((0, 0)),
        valid_mask=np.empty((0,), dtype=bool),
        n_sims=0,
        n_valid=0,
    ).save(str(empty_dir / "simulation_bank.npz"))
    PosteriorResult(
        param_names=["p0", "p1"],
        samples=np.full((5, 2), np.nan),
        posterior_mean=np.zeros(2),
        posterior_std=np.ones(2),
        map_estimate=np.zeros(2),
    ).save(str(empty_dir / "posterior_result.npz"))
    for cls_name, cid in [("OnlineSimulationBank", "b3"), ("InferPosterior", "i3")]:
        nb = factory.get_notebook_for_component(
            cls_name,
            cid,
            "xai_components/xai_tvb_sbi/inference_components.py",
            {"output_dir": str(empty_dir)},
            "xid",
            "ignored.xircuits",
        )
        _exec_notebook_cells(nb, capsys=capsys, expect_plots=False, expect_found=True)


def _make_sample_network_set():
    sn0 = Subnetwork(
        name="cortex",
        model=MontbrioPazoRoxin(),
        scheme=HeunDeterministic(dt=0.1),
        nnodes=2,
        node_indices=np.array([0, 1]),
    )
    sn0.projections = [
        IntraProjection(
            source_cvar=np.array([0]),
            target_cvar=np.array([0]),
            weights=sp.csr_matrix([[0.0, 0.2], [0.2, 0.0]]),
        )
    ]
    sn1 = Subnetwork(
        name="subcortex",
        model=MontbrioPazoRoxin(),
        scheme=HeunDeterministic(dt=0.1),
        nnodes=2,
        node_indices=np.array([2, 3]),
    )
    sn0.configure()
    sn1.configure()
    ip = InterProjection(
        source=sn0,
        target=sn1,
        source_cvar=np.array([0]),
        target_cvar=np.array([0]),
        mode_map=np.array([[1]], dtype=np.int_),
        weights=sp.csr_matrix([[0.1, 0.0], [0.0, 0.1]]),
    )
    ns = NetworkSet(subnets=[sn0, sn1], projections=[ip])
    ns.configure()
    return ns


def test_store_factory_all_datatypes_formats_and_standalone_fallback(tmp_path, monkeypatch):
    bank, post, report, result, _ = _make_sbi_artifacts(str(tmp_path / "src_art"))
    ns = _make_sample_network_set()
    ts1 = TimeSeries(
        title="Regions Monitor",
        data=np.zeros((5, 1, 2, 1)),
        time=np.arange(5, dtype=np.float64),
    )
    ts2 = TimeSeries(
        title="Regions Monitor",
        data=np.ones((5, 1, 2, 1)),
        time=np.arange(5, dtype=np.float64),
    )

    out_npz = tmp_path / "out_npz"
    p_ts1 = StoreFactory.store_data_piece(ts1, str(out_npz), "npz")
    p_ts2 = StoreFactory.store_data_piece(ts2, str(out_npz), "npz")
    assert p_ts1 != p_ts2
    assert os.path.basename(p_ts1) == "timeseries_Regions Monitor.npz"
    assert os.path.basename(p_ts2) == "timeseries_Regions Monitor_1.npz"

    p_ns_npz = StoreFactory.store_data_piece(ns, str(out_npz), "npz")
    assert p_ns_npz.endswith(".npz") and os.path.isfile(p_ns_npz)
    with np.load(p_ns_npz, allow_pickle=False) as ns_arc:
        assert "_metadata_json" in ns_arc and "proj_0_weights_data" in ns_arc

    for obj, cls in [
        (bank, SimulationBank),
        (post, AmortizedPosterior),
        (report, PosteriorCalibrationReport),
        (result, PosteriorResult),
    ]:
        p = StoreFactory.store_data_piece(obj, str(out_npz), "npz")
        assert p.endswith(".npz") and os.path.isfile(p)
        reloaded = cls.from_file(p)
        assert reloaded.gid == obj.gid

    # H5 storage with tvb_framework neocom active + reload verification across all 4 SBI datatypes
    out_h5 = tmp_path / "out_h5"
    p_ts_h5 = StoreFactory.store_data_piece(ts1, str(out_h5), "h5")
    p_ns_h5 = StoreFactory.store_data_piece(ns, str(out_h5), "h5")
    assert p_ts_h5.endswith(".h5") and os.path.isfile(p_ts_h5)
    assert p_ns_h5.endswith(".h5") and os.path.isfile(p_ns_h5)
    for obj, cls in [
        (bank, SimulationBank),
        (post, AmortizedPosterior),
        (report, PosteriorCalibrationReport),
        (result, PosteriorResult),
    ]:
        p = StoreFactory.store_data_piece(obj, str(out_h5), "h5")
        assert p.endswith(".h5") and os.path.isfile(p)
        reloaded = cls.from_file(p)
        assert reloaded.gid == obj.gid

    # H5 storage fallback when tvb_framework datatypes_registry/neocom are absent
    out_h5_fallback = tmp_path / "out_h5_standalone"
    monkeypatch.setattr(store_results, "_try_populate_datatypes_registry", lambda: False)
    monkeypatch.setattr("tvb.datatypes.inference._try_neocom_h5", lambda cls: (None, None))
    p_ns_fb = StoreFactory.store_data_piece(ns, str(out_h5_fallback), "h5")
    assert p_ns_fb.endswith(".h5") and os.path.isfile(p_ns_fb)
    import h5py

    with h5py.File(p_ns_fb, "r") as h5f:
        assert h5f.attrs["_cls_name"] == "NetworkSet"
        assert "subnets/sn_0/node_indices" in h5f
        assert "projections/p_0/mode_map" in h5f

    for obj, cls in [
        (bank, SimulationBank),
        (post, AmortizedPosterior),
        (report, PosteriorCalibrationReport),
        (result, PosteriorResult),
    ]:
        p_fb = StoreFactory.store_data_piece(obj, str(out_h5_fallback), "h5")
        assert cls.from_file(p_fb).gid == obj.gid

    # Unsupported datatype raises ValueError
    with pytest.raises(ValueError, match="Cannot store data of type"):
        StoreFactory.store_data_piece({"unsupported": 1}, str(out_npz), "npz")


def test_store_components_nested_lists_mocked_drive_bucket_and_hpc(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(store_results, "STORE_RESULTS_DIR", str(tmp_path / "stage_results"))

    bank, post, _, result, _ = _make_sbi_artifacts(str(tmp_path / "art"))
    ts = TimeSeries(title="T1", data=np.zeros((4, 1, 1, 1)), time=np.arange(4, dtype=np.float64))
    nested = [[ts], [post, (bank, result)]]
    nested_snapshot = (len(nested[0]), len(nested[1]))

    uploaded_drive = []

    class FakeSubFolder:
        path = "/fake/sub"

        def upload_local_file(self, fpath):
            assert os.path.isfile(fpath)
            uploaded_drive.append(os.path.basename(fpath))
            return type("UploadedFile", (), {"path": f"/fake/sub/{os.path.basename(fpath)}"})()

    monkeypatch.setattr(
        StoreResultsToDrive,
        "create_results_folder_in_collab",
        staticmethod(lambda collab, folder, out_dir: FakeSubFolder()),
    )

    drive_comp = StoreResultsToDrive()
    drive_comp.data_to_store.value = nested
    drive_comp.collab_name.value = "collab_demo"
    drive_comp.folder_path.value = "/runs"
    drive_comp.format.value = "npz"
    drive_comp.execute({})

    assert len(uploaded_drive) == 4
    assert (len(nested[0]), len(nested[1])) == nested_snapshot
    assert not list(tmp_path.glob("stage_results_*"))

    # Drive format='h5' + folder_path=None safety
    uploaded_drive.clear()
    drive_h5 = StoreResultsToDrive()
    drive_h5.data_to_store.value = [bank, post]
    drive_h5.collab_name.value = "collab_h5"
    drive_h5.folder_path.value = None
    drive_h5.format.value = "h5"
    drive_h5.execute({})
    assert len(uploaded_drive) == 2 and all(fn.endswith(".h5") for fn in uploaded_drive)
    assert not list(tmp_path.glob("stage_results_*"))

    # Bucket upload: all files uploaded in h5 AND npz, temp dir cleaned
    uploaded_bucket = []

    class FakeBucketWrapper:
        def upload_file_to(self, local_path, bucket_name, folder, filename):
            assert os.path.isfile(local_path)
            uploaded_bucket.append((bucket_name, filename))
            return True

    monkeypatch.setattr(store_results, "BucketWrapper", FakeBucketWrapper)
    bucket_comp = StoreResultsToBucket()
    bucket_comp.data_to_store.value = [post, result]
    bucket_comp.bucket_name.value = "bucket_demo"
    bucket_comp.folder_path.value = "runs"
    bucket_comp.format.value = "h5"
    bucket_comp.execute({})
    assert len(uploaded_bucket) == 2
    assert not list(tmp_path.glob("stage_results_*"))

    uploaded_bucket.clear()
    bucket_npz = StoreResultsToBucket()
    bucket_npz.data_to_store.value = [bank, ts]
    bucket_npz.bucket_name.value = "bucket_demo"
    bucket_npz.folder_path.value = None
    bucket_npz.format.value = "npz"
    bucket_npz.execute({})
    assert len(uploaded_bucket) == 2 and all(fn.endswith(".npz") for _, fn in uploaded_bucket)
    assert not list(tmp_path.glob("stage_results_*"))

    # Empty data_to_store cleans temp dir without calling remote upload
    empty_drive = StoreResultsToDrive()
    empty_drive.data_to_store.value = []
    empty_drive.collab_name.value = "unused"
    empty_drive.execute({})
    assert not list(tmp_path.glob("stage_results_*"))

    # Unsupported element raises ValueError AND cleans staging dir
    bad_drive = StoreResultsToDrive()
    bad_drive.data_to_store.value = [ts, 42]
    bad_drive.collab_name.value = "c"
    with pytest.raises(ValueError, match="Cannot store data of type"):
        bad_drive.execute({})
    assert not list(tmp_path.glob("stage_results_*"))

    # Upload failure keeps local files for recovery
    class FailingBucketWrapper:
        def upload_file_to(self, local_path, bucket_name, folder, filename):
            return False

    monkeypatch.setattr(store_results, "BucketWrapper", FailingBucketWrapper)
    fail_bucket = StoreResultsToBucket()
    fail_bucket.data_to_store.value = result
    fail_bucket.bucket_name.value = "bucket_demo"
    fail_bucket.format.value = "npz"
    fail_bucket.execute({})
    kept_dirs = list(tmp_path.glob("stage_results_*"))
    assert len(kept_dirs) == 1
    assert any(p.suffix == ".npz" for p in kept_dirs[0].iterdir())

    # HPC launch keeps local files and writes storage_config.json
    hpc_drive = StoreResultsToDrive()
    hpc_drive.data_to_store.value = bank
    hpc_drive.collab_name.value = "hpc_collab"
    hpc_drive.folder_path.value = None
    hpc_drive.format.value = "npz"
    hpc_drive.execute({"args": Namespace(is_hpc_launch=True)})
    assert os.path.isfile("storage_config.json")
    with open("storage_config.json", "r", encoding="utf-8") as fh:
        assert json.load(fh) == {"collab_name": "hpc_collab", "folder_path": ""}
    hpc_kept = list(tmp_path.glob("stage_results_*"))
    assert len(hpc_kept) >= 2  # previous failed bucket + this HPC drive

    # Reusing the same instance with ctx={} resets is_hpc_launch=False
    uploaded_drive.clear()
    hpc_drive.execute({})
    assert hpc_drive.is_hpc_launch is False
    assert len(uploaded_drive) == 1

    hpc_bucket = StoreResultsToBucket()
    hpc_bucket.data_to_store.value = post
    hpc_bucket.bucket_name.value = "hpc_bucket"
    hpc_bucket.folder_path.value = "/out"
    hpc_bucket.format.value = "npz"
    hpc_bucket.execute({"args": Namespace(is_hpc_launch=True)})
    with open("storage_config.json", "r", encoding="utf-8") as fh:
        assert json.load(fh) == {"bucket_name": "hpc_bucket", "folder_path": "/out"}
    uploaded_bucket.clear()
    monkeypatch.setattr(store_results, "BucketWrapper", FakeBucketWrapper)
    hpc_bucket.execute({})
    assert hpc_bucket.is_hpc_launch is False
    assert len(uploaded_bucket) == 1


def test_storage_and_viewer_audit_regressions(tmp_path, monkeypatch, capsys):
    from tvbextxircuits.handlers.component_parser import ComponentsParser
    from tvbextxircuits.tests.xircuits.test_mosaic_sbi_workflows import (
        _frontend_remap_type,
        _is_frontend_type_compatible,
    )

    monkeypatch.setattr(nb_generator, "NOTEBOOKS_DIR", str(tmp_path / "nbs"))
    monkeypatch.setattr("tvbextxircuits.utils.get_base_dir_web", lambda: str(tmp_path))

    # 1. StoreResultsToDrive / StoreResultsToBucket data_to_store accepts all output types on canvas
    parsed = {c["class"]: c for c in ComponentsParser().get_components()["components"] if c.get("class")}
    for storage_cls in ("StoreResultsToDrive", "StoreResultsToBucket"):
        dts_var = [v for v in parsed[storage_cls]["variables"] if v["name"] == "data_to_store"][0]
        tgt_dtype = _frontend_remap_type(dts_var["type"])
        assert tgt_dtype == "any"
        for src_type in (
            "SimulationBank",
            "AmortizedPosterior",
            "PosteriorCalibrationReport",
            "PosteriorResult",
            "NetworkSet",
            "TimeSeries",
            "list",
        ):
            assert _is_frontend_type_compatible(src_type, tgt_dtype)

    # 2. StoreFactory.store_network_set: MosaicNetworkH5 roundtrip AND unregistered base H5File fallback
    ns = _make_sample_network_set()
    from tvb.core.neocom import h5 as neocom_h5

    reg_dir = tmp_path / "h5_registered"
    p_reg = StoreFactory.store_data_piece(ns, str(reg_dir), "h5")
    reloaded_ns = neocom_h5.load(p_reg)
    assert isinstance(reloaded_ns, NetworkSet)
    assert reloaded_ns.gid == ns.gid
    assert [sn.name for sn in reloaded_ns.subnets] == ["cortex", "subcortex"]

    unreg_dir = tmp_path / "h5_unregistered_fallback"
    monkeypatch.setattr(
        neocom_h5.REGISTRY,
        "get_h5file_for_datatype",
        lambda dt_cls: neocom_h5.H5File,
    )
    p_unreg = StoreFactory.store_data_piece(ns, str(unreg_dir), "h5")
    import h5py

    with h5py.File(p_unreg, "r") as h5f:
        assert h5f.attrs["_cls_name"] == "NetworkSet"
        assert "subnets/sn_0/node_indices" in h5f
        assert "projections/p_0/mode_map" in h5f

    # 3. determine_component_class refuses non-package arbitrary local file execution & path traversal
    marker_file = tmp_path / "executed.txt"
    evil_py = tmp_path / "evil_comp.py"
    evil_py.write_text(
        f"from pathlib import Path\nPath({repr(str(marker_file))}).write_text('pwned')\nclass Evil: pass\n",
        encoding="utf-8",
    )
    assert determine_component_class("Evil", str(evil_py)) is None
    assert determine_component_class("Evil", "xai_components/../evil_comp.py") is None
    assert determine_component_class("Evil", "xai_components/xai_tvb_sbi/not_a_py.txt") is None
    assert not marker_file.exists()

    # 4. _resolve_sbi_viewer_output_dir parity when both output_dir and xircuits_filename are empty
    assert nb_generator._resolve_sbi_viewer_output_dir({}, "") is None
    assert resolve_sbi_output_dir(None, {"args": Namespace(is_hpc_launch=False, xircuits_filename="")}) is None
    factory = NotebookFactory()
    empty_nb = factory.get_notebook_for_component(
        "OnlineSimulationBank",
        "b_empty",
        "xai_components/xai_tvb_sbi/inference_components.py",
        {},
        "xid",
        "",
    )
    _exec_notebook_cells(empty_nb, capsys=capsys, expect_plots=False, expect_found=False)

    # 5. Viewers handle 1D PosteriorResult, validation_fraction=0.0 CDE, and 3D token SimulationBank
    edge_dir = tmp_path / "viewer_edge"
    edge_dir.mkdir()
    prior1 = ProductPrior([BoxUniform([0.1], [1.0])], names=["a"])
    th1 = prior1.sample(12, seed=5).astype(np.float32)
    x_tok = th1[:, :, None] * np.ones((1, 4, 3), dtype=np.float32)
    tok_bank = SimulationBank(
        theta=th1,
        features=x_tok,
        valid_mask=np.ones(12, dtype=bool),
        param_names=["a"],
        feature_names=[f"t_{i}" for i in range(12)],
        feature_config={"token_shape": [4, 3]},
        n_sims=12,
        n_valid=12,
    )
    tok_bank.save(str(edge_dir / "simulation_bank.npz"))

    npe_noval = NPE(estimator="MAF", ensemble_size=1, backend="numpy")
    npe_noval.fit(
        prior1,
        th1,
        x_tok.reshape(12, -1),
        n_epochs=3,
        batch_size=4,
        validation_fraction=0.0,
        patience=0,
        seed=5,
    )
    post_noval = npe_noval.to_datatype(param_names=["a"])
    post_noval.save(str(edge_dir / "amortized_posterior.npz"))

    res_1d = infer_posterior(
        post_noval,
        x_tok[0].reshape(-1),
        n_samples=40,
        compute_active_subspace=True,
        seed=0,
    )
    res_1d.save(str(edge_dir / "posterior_result.npz"))
    np.save(str(edge_dir / "true_theta.npy"), np.asarray(th1[0], dtype=np.float64))

    for cls_name, cid in [
        ("OnlineSimulationBank", "tok1"),
        ("TrainPosteriorCDE", "noval1"),
        ("InferPosterior", "dim1"),
    ]:
        nb = factory.get_notebook_for_component(
            cls_name,
            cid,
            "xai_components/xai_tvb_sbi/inference_components.py",
            {"output_dir": str(edge_dir)},
            "xid",
            "edge.xircuits",
        )
        out_txt = _exec_notebook_cells(nb, capsys=capsys, expect_plots=True, expect_found=True)
        if cls_name == "OnlineSimulationBank":
            # Verify 3D token shape was printed (not "No summary features available")
            assert "token_features_shape: (12, 4, 3)" in out_txt
            assert "No summary features available" not in out_txt


def test_parse_array_literal_oom_hardening_and_utils_helpers():
    from xai_components.utils import (
        normalize_xircuits_stem,
        parse_array_literal,
        strip_literal_quotes,
    )

    assert strip_literal_quotes(" 'hello' ") == "hello"
    assert strip_literal_quotes(None) == ""
    assert normalize_xircuits_stem('"/tmp/my-flow.xircuits"') == "my_flow"

    # Valid literals continue to parse cleanly
    assert parse_array_literal('np.zeros(3, dtype="float32")').dtype == np.float32
    assert parse_array_literal("np.eye(3, M=None)").shape == (3, 3)
    assert parse_array_literal("np.linspace(0, 1, 5)").shape == (5,)

    # Memory-allocation DoS bypasses are rejected
    for expr in (
        'np.zeros(1, dtype="S1000000000")',
        'np.zeros(1, dtype="(100000000,)f8")',
        'np.zeros(1, "S1000000000")',
        'np.zeros(1, dtype="O")',
        "np.eye(10000, M=None)",
        "np.linspace(np.zeros(1000), np.ones(1000), 1000000)",
    ):
        with pytest.raises(ValueError):
            parse_array_literal(expr)


def test_storage_drive_failure_network_set_and_unsupported_format(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(store_results, "STORE_RESULTS_DIR", str(tmp_path / "stage_edge"))

    ns = _make_sample_network_set()
    ts = TimeSeries(title="T_edge", data=np.zeros((3, 1, 1, 1)), time=np.arange(3, dtype=np.float64))

    # Unsupported format raises NotImplementedError across datatypes
    for obj in (ts, ns):
        with pytest.raises(NotImplementedError):
            StoreFactory.store_data_piece(obj, str(tmp_path / "bad_fmt"), "csv")

    # StoreResultsToDrive upload failure (create_results_folder_in_collab -> False) keeps staging dir
    monkeypatch.setattr(
        StoreResultsToDrive,
        "create_results_folder_in_collab",
        staticmethod(lambda collab, folder, out_dir: False),
    )
    fail_drive = StoreResultsToDrive()
    fail_drive.data_to_store.value = ns
    fail_drive.collab_name.value = "missing_collab"
    fail_drive.format.value = "npz"
    fail_drive.execute({})
    kept = list(tmp_path.glob("stage_edge_*"))
    assert len(kept) == 1
    assert any(p.name.startswith("NetworkSet_") and p.suffix == ".npz" for p in kept[0].iterdir())

    # NetworkSet stored via StoreResultsToDrive.execute() and StoreResultsToBucket.execute()
    drive_uploaded = []

    class FakeSubFolder:
        path = "/fake/ns"

        def upload_local_file(self, fpath):
            assert os.path.isfile(fpath)
            drive_uploaded.append(os.path.basename(fpath))
            return type("UploadedFile", (), {"path": f"/fake/ns/{os.path.basename(fpath)}"})()

    monkeypatch.setattr(
        StoreResultsToDrive,
        "create_results_folder_in_collab",
        staticmethod(lambda collab, folder, out_dir: FakeSubFolder()),
    )
    ok_drive = StoreResultsToDrive()
    ok_drive.data_to_store.value = ns
    ok_drive.collab_name.value = "collab_ns"
    ok_drive.format.value = "h5"
    ok_drive.execute({})
    assert len(drive_uploaded) == 1 and drive_uploaded[0].startswith("NetworkSet_") and drive_uploaded[0].endswith(".h5")

    bucket_uploaded = []

    class FakeBucketWrapper:
        def upload_file_to(self, local_path, bucket_name, folder, filename):
            assert os.path.isfile(local_path)
            bucket_uploaded.append((bucket_name, filename))
            return True

    monkeypatch.setattr(store_results, "BucketWrapper", FakeBucketWrapper)
    ok_bucket = StoreResultsToBucket()
    ok_bucket.data_to_store.value = ns
    ok_bucket.bucket_name.value = "bucket_ns"
    ok_bucket.format.value = "npz"
    ok_bucket.execute({})
    assert len(bucket_uploaded) == 1 and bucket_uploaded[0][1].startswith("NetworkSet_") and bucket_uploaded[0][1].endswith(".npz")
