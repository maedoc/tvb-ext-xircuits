# -*- coding: utf-8 -*-
#
# "TheVirtualBrain - Widgets" package
#
# (c) 2022-2026, TVB Widgets Team
#

from argparse import Namespace
import pathlib

import numpy as np
import pytest
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.inference import (
    AmortizedPosterior,
    PosteriorCalibrationReport,
    PosteriorResult,
    SimulationBank,
)
from tvb.datatypes.time_series import TimeSeriesRegion
from tvb.inference.features_pipeline import FeaturePipeline
from tvb.inference.priors import BoxUniform, Gamma, LogNormal, Normal, ProductPrior, TruncatedNormal
from tvb.simulator.models.wong_wang import ReducedWongWang
from tvb.simulator.monitors import TemporalAverage

from tvbextxircuits.handlers.component_parser import ComponentsParser
import xai_components.xai_tvb_mosaic as xm
import xai_components.xai_tvb_sbi as xs
from xai_components.xai_tvb_mosaic import MosaicNetworkSet, MosaicSimulator, MosaicSubnetwork
from xai_components.xai_tvb_sbi import (
    CalibratePosterior,
    FeaturePipelineConfig,
    GammaPrior,
    InferPosterior,
    LogNormalPrior,
    NormalPrior,
    OnlineSimulationBank,
    ProductPriorConfig,
    TrainPosteriorCDE,
    UniformPrior,
    resolve_sbi_output_dir,
)


def _toy_callable_sim(theta, seed=0):
    rng = np.random.default_rng(int(seed))
    t = np.arange(32, dtype=np.float64)
    a = float(theta[0])
    b = float(theta[1]) if len(theta) > 1 else 0.0
    sig = a * np.sin(0.2 * t) + b + 0.05 * rng.standard_normal(t.size)
    return sig[:, None, None, None]


def _make_2node_network():
    conn = Connectivity(
        weights=np.array([[0.0, 0.2], [0.2, 0.0]], dtype=np.float64),
        tract_lengths=np.array([[0.0, 5.0], [5.0, 0.0]], dtype=np.float64),
        region_labels=np.array(["R0", "R1"]),
        centres=np.zeros((2, 3), dtype=np.float64),
        speed=np.array([5.0]),
    )
    conn.configure()

    sn = MosaicSubnetwork()
    sn.name.value = "ctx"
    sn.model.value = ReducedWongWang()
    sn.nnodes.value = 2
    sn.node_indices.value = [0, 1]
    sn.execute(None)

    ns = MosaicNetworkSet()
    ns.subnets.value = [sn.subnetwork.value]
    ns.connectivity.value = conn
    ns.execute(None)
    return ns.network_set.value, conn


def test_components_parser_discovers_all_16_new_components_and_zero_arg_init():
    parser = ComponentsParser()
    parsed = parser.get_components()
    assert parsed["error_msg"] == ""

    mosaic_found = {c["task"]: c for c in parsed["components"] if c["category"] == "TVB_MOSAIC"}
    sbi_found = {c["task"]: c for c in parsed["components"] if c["category"] == "TVB_SBI"}

    expected_mosaic = set(xm.__all__)
    expected_sbi = set(xs.__all__) - {"resolve_sbi_output_dir"}

    assert set(mosaic_found.keys()) == expected_mosaic
    assert set(sbi_found.keys()) == expected_sbi

    viewer_comps = {
        "OnlineSimulationBank",
        "TrainPosteriorCDE",
        "CalibratePosterior",
        "InferPosterior",
    }
    for name, info in {**mosaic_found, **sbi_found}.items():
        assert info["has_widget"] is (name in viewer_comps)

    # Zero-arg construction succeeds cleanly and tvb_ht_class is absent
    from tvbextxircuits.handlers.json_parser import object_parse

    for cls_name in list(expected_mosaic) + list(expected_sbi):
        cls = getattr(xm, cls_name, None) or getattr(xs, cls_name)
        assert not hasattr(cls, "tvb_ht_class")
        inst = cls()
        assert hasattr(inst, "execute")
        assert inst.next is None
        with pytest.raises(AttributeError):
            object_parse(inst)

    # Ensure no `from __future__ import annotations` in new component directories
    root = pathlib.Path(xs.__file__).resolve().parents[1]
    for folder in ("xai_tvb_mosaic", "xai_tvb_sbi"):
        for py_file in (root / folder).glob("*.py"):
            text = py_file.read_text(encoding="utf-8")
            assert "from __future__ import annotations" not in text


def test_prior_components_and_product_prior_config():
    prev = []

    u_comp = UniformPrior()
    u_comp.name.value = "ctx.a"
    u_comp.low.value = 0.1
    u_comp.high.value = 0.5
    u_comp.previous_priors.value = prev
    u_comp.execute(None)
    assert isinstance(u_comp.prior.value, BoxUniform)
    assert prev == []
    assert len(u_comp.priors_list.value) == 1

    g_comp = GammaPrior()
    g_comp.name.value = "g"
    g_comp.shape.value = 2.0
    g_comp.rate.value = 1.5
    g_comp.previous_priors.value = u_comp.priors_list.value
    g_comp.execute(None)
    assert isinstance(g_comp.prior.value, Gamma)

    ln_comp = LogNormalPrior()
    ln_comp.name.value = "ln"
    ln_comp.mu.value = 0.0
    ln_comp.sigma.value = 0.25
    ln_comp.previous_priors.value = g_comp.priors_list.value
    ln_comp.execute(None)
    assert isinstance(ln_comp.prior.value, LogNormal)

    # NormalPrior unbounded
    n_comp = NormalPrior()
    n_comp.name.value = "n_unbounded"
    n_comp.mu.value = 0.3
    n_comp.sigma.value = 0.1
    n_comp.execute(None)
    assert isinstance(n_comp.prior.value, Normal)

    # NormalPrior single-bound error
    n_bad_single = NormalPrior()
    n_bad_single.mu.value = 0.3
    n_bad_single.sigma.value = 0.1
    n_bad_single.low.value = 0.0
    with pytest.raises(ValueError, match="both 'low' and 'high'"):
        n_bad_single.execute(None)

    # NormalPrior invalid low >= high
    n_bad_order = NormalPrior()
    n_bad_order.mu.value = 0.3
    n_bad_order.sigma.value = 0.1
    n_bad_order.low.value = 0.5
    n_bad_order.high.value = 0.2
    with pytest.raises(ValueError, match="low < high"):
        n_bad_order.execute(None)

    # NormalPrior truncated
    tn_comp = NormalPrior()
    tn_comp.name.value = "n_trunc"
    tn_comp.mu.value = 0.3
    tn_comp.sigma.value = 0.2
    tn_comp.low.value = 0.0
    tn_comp.high.value = 1.0
    tn_comp.previous_priors.value = ln_comp.priors_list.value
    tn_comp.execute(None)
    assert isinstance(tn_comp.prior.value, TruncatedNormal)

    # ProductPriorConfig from list
    pp_comp = ProductPriorConfig()
    pp_comp.priors.value = tn_comp.priors_list.value
    pp_comp.execute(None)
    pp = pp_comp.product_prior.value
    assert isinstance(pp, ProductPrior)
    assert pp.dim == 4
    assert pp_comp.param_names_out.value == ["ctx.a", "g", "ln", "n_trunc"]

    # ProductPriorConfig from dict
    pp_dict = ProductPriorConfig()
    pp_dict.priors.value = {"p0": u_comp.prior.value, "p1": n_comp.prior.value}
    pp_dict.transforms.value = ["identity", "exp"]
    pp_dict.execute(None)
    assert pp_dict.param_names_out.value == ["p0", "p1"]
    assert pp_dict.product_prior.value.transforms == ["identity", "exp"]


def test_feature_pipeline_config_sc_tril_auto_extraction():
    w = np.array([[0.0, 0.5, 0.1], [0.5, 0.0, 0.8], [0.1, 0.8, 0.0]], dtype=np.float64)
    conn = Connectivity(
        weights=w,
        tract_lengths=np.ones((3, 3)),
        region_labels=np.array(["A", "B", "C"]),
        centres=np.zeros((3, 3)),
    )
    conn.configure()

    fp_comp = FeaturePipelineConfig()
    fp_comp.features.value = ["mean", "fc_sc_corr"]
    fp_comp.connectivity.value = conn
    fp_comp.burn_in_ms.value = 0.0
    fp_comp.execute(None)

    fp = fp_comp.feature_pipeline.value
    assert isinstance(fp, FeaturePipeline)
    expected_tril = w[np.tril_indices(3, k=-1)]
    np.testing.assert_allclose(fp.sc_tril, expected_tril)

    rng = np.random.default_rng(7)
    trace = rng.standard_normal((1, 40, 1, 3, 1))
    feats = fp.transform(trace, fs=100.0)
    assert feats.shape == (1, 4)
    assert np.all(np.isfinite(feats))


def test_resolve_sbi_output_dir_and_simulation_bank_persistence(tmp_path, monkeypatch):
    assert resolve_sbi_output_dir(None, None) is None

    explicit_dir = tmp_path / "explicit_sbi"
    assert resolve_sbi_output_dir(str(explicit_dir), None) == str(explicit_dir)
    assert explicit_dir.is_dir()

    monkeypatch.setattr("tvbextxircuits.utils.get_base_dir_web", lambda: str(tmp_path))
    ctx = {"args": Namespace(is_hpc_launch=False, xircuits_filename="demo_flow")}
    resolved = resolve_sbi_output_dir(None, ctx)
    assert resolved == str(tmp_path / "output" / "output_demo_flow")

    pp_comp = ProductPriorConfig()
    pp_comp.priors.value = {
        "a": BoxUniform([0.1], [1.0]),
        "b": Normal(0.0, 0.5),
    }
    pp_comp.execute(None)

    fp_comp = FeaturePipelineConfig()
    fp_comp.features.value = ["mean", "std"]
    fp_comp.execute(None)

    bank_comp = OnlineSimulationBank()
    bank_comp.simulator_or_net.value = _toy_callable_sim
    bank_comp.prior.value = pp_comp.product_prior.value
    bank_comp.feature_pipeline.value = fp_comp.feature_pipeline.value
    bank_comp.n_sims.value = 16
    bank_comp.output_dir.value = str(tmp_path / "bank_out")
    bank_comp.execute(None)

    bank = bank_comp.simulation_bank.value
    assert isinstance(bank, SimulationBank)
    assert bank_comp.theta.value.shape == (16, 2)
    assert bank_comp.features.value.shape == (16, 2)
    saved_path = tmp_path / "bank_out" / "simulation_bank.npz"
    assert saved_path.is_file()
    reloaded = SimulationBank.from_file(saved_path)
    np.testing.assert_allclose(reloaded.theta, bank.theta)


@pytest.mark.parametrize("estimator_kind", ["MDN", "MAF", "NSF"])
def test_train_calibrate_and_infer_across_vector_estimators(tmp_path, estimator_kind):
    prior = ProductPrior(
        [BoxUniform([0.1], [1.0]), Normal(0.0, 0.5)],
        names=["a", "b"],
    )
    fp = FeaturePipeline(["mean", "std"])

    bank_comp = OnlineSimulationBank()
    bank_comp.simulator_or_net.value = _toy_callable_sim
    bank_comp.prior.value = prior
    bank_comp.feature_pipeline.value = fp
    bank_comp.n_sims.value = 30
    bank_comp.seed.value = 11
    bank_comp.execute(None)
    train_bank = bank_comp.simulation_bank.value

    cal_bank_comp = OnlineSimulationBank()
    cal_bank_comp.simulator_or_net.value = _toy_callable_sim
    cal_bank_comp.prior.value = prior
    cal_bank_comp.feature_pipeline.value = fp
    cal_bank_comp.n_sims.value = 10
    cal_bank_comp.seed.value = 99
    cal_bank_comp.execute(None)
    cal_bank = cal_bank_comp.simulation_bank.value

    train_comp = TrainPosteriorCDE()
    train_comp.prior.value = prior
    train_comp.simulation_bank.value = train_bank
    train_comp.estimator.value = estimator_kind
    train_comp.ensemble_size.value = 2 if estimator_kind == "MAF" else 1
    train_comp.hidden_dims.value = [12, 12]
    train_comp.n_transforms.value = 2
    train_comp.n_components.value = 3
    train_comp.n_bins.value = 4
    train_comp.epochs.value = 6
    train_comp.batch_size.value = 16
    train_comp.patience.value = 0
    train_comp.output_dir.value = str(tmp_path / estimator_kind)
    train_comp.execute(None)

    post = train_comp.posterior.value
    assert isinstance(post, AmortizedPosterior)
    assert post.estimator_kind == estimator_kind
    assert (tmp_path / estimator_kind / "amortized_posterior.npz").is_file()

    # Calibrate via calibration_bank
    cal_comp = CalibratePosterior()
    cal_comp.posterior.value = post
    cal_comp.calibration_bank.value = cal_bank
    cal_comp.n_posterior_samples.value = 40
    cal_comp.output_dir.value = str(tmp_path / estimator_kind)
    cal_comp.execute(None)
    report = cal_comp.calibration_report.value
    assert isinstance(report, PosteriorCalibrationReport)
    assert report.n_calibration == 10
    assert (tmp_path / estimator_kind / "calibration_report.npz").is_file()

    # Calibrate via explicit (theta_cal, x_cal)
    cal_arr_comp = CalibratePosterior()
    cal_arr_comp.posterior.value = post
    cal_arr_comp.prior.value = prior
    cal_arr_comp.theta_cal.value = cal_bank.theta
    cal_arr_comp.x_cal.value = cal_bank.features
    cal_arr_comp.n_posterior_samples.value = 30
    cal_arr_comp.execute(None)
    assert cal_arr_comp.calibration_report.value.sbc_ranks.shape == (10, 2)

    # Infer from direct x_obs, SimulationBank row, and raw (time, data) tuple
    inf_vec = InferPosterior()
    inf_vec.posterior.value = post
    inf_vec.x_obs.value = cal_bank.features[0]
    inf_vec.n_samples.value = 50
    inf_vec.true_theta.value = cal_bank.theta[0]
    inf_vec.output_dir.value = str(tmp_path / estimator_kind)
    inf_vec.execute(None)
    assert isinstance(inf_vec.posterior_result.value, PosteriorResult)
    assert inf_vec.samples.value.shape == (50, 2)
    assert inf_vec.map_estimate.value.shape == (2,)
    assert (tmp_path / estimator_kind / "posterior_result.npz").is_file()
    assert (tmp_path / estimator_kind / "true_theta.npy").is_file()

    inf_bank = InferPosterior()
    inf_bank.posterior.value = post
    inf_bank.observed_data.value = cal_bank
    inf_bank.obs_idx.value = 2
    inf_bank.n_samples.value = 30
    inf_bank.compute_active_subspace.value = False
    inf_bank.execute(None)
    assert inf_bank.samples.value.shape == (30, 2)

    t_obs = np.arange(32, dtype=np.float64)
    y_obs = _toy_callable_sim(np.array([0.4, 0.1]), seed=5)
    inf_tuple = InferPosterior()
    inf_tuple.posterior.value = post
    inf_tuple.observed_data.value = (t_obs, y_obs[:, 0, :, :])
    inf_tuple.feature_pipeline.value = fp
    inf_tuple.n_samples.value = 30
    inf_tuple.execute(None)
    assert inf_tuple.samples.value.shape == (30, 2)


def test_train_attnmaf_tokens_and_online_mosaic_workflow(tmp_path):
    # 1. AttnMAF over 3D token bank with attn_bias
    prior_tok = ProductPrior([BoxUniform([0.1], [1.0])], names=["a"])
    rng = np.random.default_rng(123)
    theta_tok = prior_tok.sample(24, seed=123).astype(np.float32)
    x_tok = (
        theta_tok[:, :, None] * np.ones((1, 4, 3), dtype=np.float32)
        + 0.05 * rng.standard_normal((24, 4, 3)).astype(np.float32)
    )
    tok_bank = SimulationBank(
        theta=theta_tok,
        features=x_tok,
        param_names=["a"],
        feature_names=[f"t_{i}" for i in range(12)],
        prior_spec=prior_tok.to_dict(),
        feature_config={"token_shape": [4, 3]},
    )

    tr_attn = TrainPosteriorCDE()
    tr_attn.prior.value = prior_tok
    tr_attn.simulation_bank.value = tok_bank
    tr_attn.estimator.value = "AttnMAF"
    tr_attn.hidden_dims.value = [12]
    tr_attn.n_transforms.value = 2
    tr_attn.attn_bias.value = np.zeros((4, 4), dtype=np.float64)
    tr_attn.estimator_kwargs.value = {"d_model": 8, "n_heads": 2, "enc_blocks": 1}
    tr_attn.epochs.value = 5
    tr_attn.batch_size.value = 8
    tr_attn.patience.value = 0
    tr_attn.execute(None)

    post_attn = tr_attn.posterior.value
    assert post_attn.estimator_kind == "AttnMAF"

    inf_attn = InferPosterior()
    inf_attn.posterior.value = post_attn
    inf_attn.observed_data.value = tok_bank
    inf_attn.obs_idx.value = 0
    inf_attn.n_samples.value = 25
    inf_attn.execute(None)
    assert inf_attn.samples.value.shape == (25, 1)

    # 2. Online mode + inline simulator calibration + Mosaic TimeSeries inference
    net, conn = _make_2node_network()

    u_comp = UniformPrior()
    u_comp.name.value = "ctx.a"
    u_comp.low.value = 0.2
    u_comp.high.value = 0.4
    u_comp.execute(None)

    pp_comp = ProductPriorConfig()
    pp_comp.priors.value = [u_comp.prior.value]
    pp_comp.execute(None)

    fp_comp = FeaturePipelineConfig()
    fp_comp.features.value = ["mean", "std"]
    fp_comp.execute(None)

    tr_online = TrainPosteriorCDE()
    tr_online.prior.value = pp_comp.product_prior.value
    tr_online.simulator_or_net.value = net
    tr_online.feature_pipeline.value = fp_comp.feature_pipeline.value
    tr_online.estimator.value = "MAF"
    tr_online.hidden_dims.value = [12, 12]
    tr_online.n_transforms.value = 2
    tr_online.epochs.value = 5
    tr_online.batch_size.value = 8
    tr_online.patience.value = 0
    tr_online.n_sims.value = 16
    tr_online.simulation_length.value = 10.0
    tr_online.monitors.value = [TemporalAverage(period=1.0)]
    tr_online.return_bank.value = True
    tr_online.execute(None)

    assert isinstance(tr_online.posterior.value, AmortizedPosterior)
    assert isinstance(tr_online.simulation_bank_out.value, SimulationBank)

    # Calibration using inline simulator_or_net
    cal_inline = CalibratePosterior()
    cal_inline.posterior.value = tr_online.posterior.value
    cal_inline.simulator_or_net.value = net
    cal_inline.prior.value = pp_comp.product_prior.value
    cal_inline.feature_pipeline.value = fp_comp.feature_pipeline.value
    cal_inline.n_calibration.value = 6
    cal_inline.n_posterior_samples.value = 25
    cal_inline.simulation_length.value = 10.0
    cal_inline.monitors.value = [TemporalAverage(period=1.0)]
    cal_inline.execute(None)
    assert cal_inline.calibration_report.value.n_calibration == 6

    # Simulate observation via MosaicSimulator -> TimeSeriesRegion -> InferPosterior
    sim_comp = MosaicSimulator()
    sim_comp.network_set.value = net
    sim_comp.monitors.value = [TemporalAverage(period=1.0)]
    sim_comp.simulation_length.value = 10.0
    sim_comp.connectivity.value = conn
    sim_comp.execute(None)
    ts_list = sim_comp.time_series_list.value
    assert isinstance(ts_list[0], TimeSeriesRegion)

    inf_ts = InferPosterior()
    inf_ts.posterior.value = tr_online.posterior.value
    inf_ts.observed_data.value = ts_list[0]
    inf_ts.feature_pipeline.value = fp_comp.feature_pipeline.value
    inf_ts.n_samples.value = 25
    inf_ts.output_dir.value = str(tmp_path / "mosaic_obs")
    inf_ts.execute(None)
    assert inf_ts.samples.value.shape == (25, 1)
    assert (tmp_path / "mosaic_obs" / "posterior_result.npz").is_file()
    assert not (tmp_path / "mosaic_obs" / "true_theta.npy").exists()

    # Reloaded AmortizedPosterior from file + [TimeSeries] list input
    saved_post_path = tmp_path / "post_reload.npz"
    tr_online.posterior.value.save(saved_post_path)
    reloaded_post = AmortizedPosterior.from_file(saved_post_path)
    inf_list_ts = InferPosterior()
    inf_list_ts.posterior.value = reloaded_post
    inf_list_ts.observed_data.value = ts_list
    inf_list_ts.n_samples.value = 20
    inf_list_ts.execute(None)
    assert inf_list_ts.samples.value.shape == (20, 1)

    # Infer from MosaicSimulator results list [(time, data)]
    inf_res_list = InferPosterior()
    inf_res_list.posterior.value = reloaded_post
    inf_res_list.observed_data.value = sim_comp.results.value
    inf_res_list.n_samples.value = 20
    inf_res_list.execute(None)
    assert inf_res_list.samples.value.shape == (20, 1)
    assert np.all(np.isfinite(inf_res_list.samples.value))


def test_sbi_review_validations_and_edge_cases(tmp_path):
    from xai_components.xai_tvb_sbi._common import parse_optional_array

    # 1. parse_optional_array("None") returns None cleanly
    assert parse_optional_array("None") is None
    assert parse_optional_array("'None'") is None

    # 2. Empty parameter arrays and TruncatedNormal shape mismatch rejected
    for empty_val in ([], "[]"):
        u_bad = UniformPrior()
        u_bad.low.value = empty_val
        u_bad.high.value = [1.0]
        with pytest.raises(ValueError, match="empty"):
            u_bad.execute(None)

        g_bad = GammaPrior()
        g_bad.shape.value = empty_val
        g_bad.rate.value = 1.0
        with pytest.raises(ValueError, match="empty"):
            g_bad.execute(None)

        ln_bad = LogNormalPrior()
        ln_bad.mu.value = empty_val
        ln_bad.sigma.value = 1.0
        with pytest.raises(ValueError, match="empty"):
            ln_bad.execute(None)

        n_bad = NormalPrior()
        n_bad.mu.value = empty_val
        n_bad.sigma.value = 1.0
        with pytest.raises(ValueError, match="empty"):
            n_bad.execute(None)

    tn_mismatch = NormalPrior()
    tn_mismatch.mu.value = [0.0, 0.5]
    tn_mismatch.sigma.value = [0.2, 0.2]
    tn_mismatch.low.value = [-1.0, -2.0, -3.0]
    tn_mismatch.high.value = [1.0, 2.0, 3.0]
    with pytest.raises(ValueError, match="matching mu.shape"):
        tn_mismatch.execute(None)

    # 3. ProductPriorConfig deep-copies upstream marginals (no mutation of original names)
    u_orig = BoxUniform([0.0], [1.0], names=["orig_name"])
    pp_copy = ProductPriorConfig()
    pp_copy.priors.value = [u_orig]
    pp_copy.param_names.value = ["renamed_param"]
    pp_copy.execute(None)
    assert pp_copy.param_names_out.value == ["renamed_param"]
    assert u_orig.names == ["orig_name"]

    # 4. FeaturePipelineConfig roi_subset + sc_tril & empty features error
    conn3 = Connectivity(
        weights=np.array([[0.0, 0.2, 0.9], [0.2, 0.0, 0.4], [0.9, 0.4, 0.0]]),
        tract_lengths=np.ones((3, 3)),
        region_labels=np.array(["R0", "R1", "R2"]),
        centres=np.zeros((3, 3)),
    )
    conn3.configure()
    fp_roi = FeaturePipelineConfig()
    fp_roi.features.value = ["mean", "fc_sc_corr"]
    fp_roi.connectivity.value = conn3
    fp_roi.spatial_reduction.value = "roi_subset"
    fp_roi.roi_indices.value = [0, 2]
    fp_roi.execute(None)
    np.testing.assert_allclose(fp_roi.feature_pipeline.value.sc_tril, [0.9])

    fp_empty = FeaturePipelineConfig()
    fp_empty.features.value = []
    with pytest.raises(ValueError, match="empty"):
        fp_empty.execute(None)

    # 5. CalibratePosterior default seed separation + TrainPosteriorCDE ambiguity & valid_mask filter
    bank_comp = OnlineSimulationBank()
    prior2 = ProductPrior([BoxUniform([0.1], [1.0]), Normal(0.0, 0.5)], names=["a", "b"])
    fp2 = FeaturePipeline(["mean", "std"])
    bank_comp.simulator_or_net.value = _toy_callable_sim
    bank_comp.prior.value = prior2
    bank_comp.feature_pipeline.value = fp2
    bank_comp.n_sims.value = 16
    bank_comp.execute(None)

    cal_default = CalibratePosterior()
    assert cal_default.seed.value == 10042
    assert cal_default.seed.value != bank_comp.seed.value

    # TrainPosteriorCDE rejects ambiguous dual inputs
    tr_amb = TrainPosteriorCDE()
    tr_amb.prior.value = prior2
    tr_amb.simulation_bank.value = bank_comp.simulation_bank.value
    tr_amb.simulator_or_net.value = _toy_callable_sim
    with pytest.raises(ValueError, match="not both"):
        tr_amb.execute(None)

    # TrainPosteriorCDE rejects attn_bias for non-AttnMAF
    tr_bad_bias = TrainPosteriorCDE()
    tr_bad_bias.prior.value = prior2
    tr_bad_bias.simulation_bank.value = bank_comp.simulation_bank.value
    tr_bad_bias.estimator.value = "MAF"
    tr_bad_bias.attn_bias.value = np.zeros((2, 2))
    with pytest.raises(ValueError, match="AttnMAF"):
        tr_bad_bias.execute(None)

    # Bank mode filters out invalid rows marked False in valid_mask (e.g. discard_invalid=False banks)
    th_mix = bank_comp.theta.value.copy()
    feat_mix = bank_comp.features.value.copy()
    feat_mix[0, :] = np.nan
    vm = np.ones(len(th_mix), dtype=bool)
    vm[0] = False
    dirty_bank = SimulationBank(
        theta=th_mix,
        features=feat_mix,
        valid_mask=vm,
        param_names=["a", "b"],
        feature_names=bank_comp.simulation_bank.value.feature_names,
        n_sims=len(th_mix),
        n_valid=int(vm.sum()),
    )
    tr_clean = TrainPosteriorCDE()
    tr_clean.prior.value = prior2
    tr_clean.simulation_bank.value = dirty_bank
    tr_clean.estimator.value = "MAF"
    tr_clean.epochs.value = 4
    tr_clean.batch_size.value = 8
    tr_clean.patience.value = 0
    tr_clean.execute(None)
    assert tr_clean.posterior.value is not None

    # 6. InferPosterior rejects negative/OOB obs_idx and runtime attn_bias on cpp AttnMAF posterior
    post_maf = tr_clean.posterior.value
    for bad_idx in (-1, 999):
        inf_bad_bank = InferPosterior()
        inf_bad_bank.posterior.value = post_maf
        inf_bad_bank.observed_data.value = dirty_bank
        inf_bad_bank.obs_idx.value = bad_idx
        with pytest.raises((ValueError, IndexError)):
            inf_bad_bank.execute(None)

        inf_bad_vec = InferPosterior()
        inf_bad_vec.posterior.value = post_maf
        inf_bad_vec.x_obs.value = np.zeros((3, feat_mix.shape[1]))
        inf_bad_vec.obs_idx.value = bad_idx
        with pytest.raises((ValueError, IndexError)):
            inf_bad_vec.execute(None)

    # AttnMAF cpp runtime attn_bias rejection
    prior1 = ProductPrior([BoxUniform([0.1], [1.0])], names=["a"])
    rng = np.random.default_rng(1)
    th1 = prior1.sample(16, seed=1).astype(np.float32)
    x1 = th1[:, :, None] * np.ones((1, 4, 2), dtype=np.float32) + 0.05 * rng.standard_normal((16, 4, 2)).astype(np.float32)
    tok_b = SimulationBank(
        theta=th1,
        features=x1,
        param_names=["a"],
        feature_config={"token_shape": [4, 2]},
    )
    tr_a = TrainPosteriorCDE()
    tr_a.prior.value = prior1
    tr_a.simulation_bank.value = tok_b
    tr_a.estimator.value = "AttnMAF"
    tr_a.hidden_dims.value = [8]
    tr_a.n_transforms.value = 1
    tr_a.attn_bias.value = np.zeros((4, 4))
    tr_a.estimator_kwargs.value = {"d_model": 8, "n_heads": 2, "enc_blocks": 1}
    tr_a.epochs.value = 3
    tr_a.batch_size.value = 8
    tr_a.patience.value = 0
    tr_a.execute(None)

    if tr_a.posterior.value.backend_kind == "cpp":
        inf_bias_cpp = InferPosterior()
        inf_bias_cpp.posterior.value = tr_a.posterior.value
        inf_bias_cpp.observed_data.value = tok_b
        inf_bias_cpp.attn_bias.value = np.zeros((4, 4))
        with pytest.raises(ValueError, match="backend='numpy'"):
            inf_bias_cpp.execute(None)

    # 7. Multi-monitor list[TimeSeriesRegion, TimeSeriesRegion] with duplicate title handled safely
    sn3 = MosaicSubnetwork()
    sn3.name.value = "r3"
    sn3.model.value = ReducedWongWang()
    sn3.nnodes.value = 3
    sn3.node_indices.value = [0, 1, 2]
    sn3.execute(None)

    ns3 = MosaicNetworkSet()
    ns3.subnets.value = [sn3.subnetwork.value]
    ns3.connectivity.value = conn3
    ns3.execute(None)

    fp_multi = FeaturePipeline(["mean", "std"], monitor_names=[0, 1])
    mons_dup = [TemporalAverage(period=1.0), TemporalAverage(period=2.0)]
    u3 = UniformPrior()
    u3.name.value = "r3.a"
    u3.low.value = 0.2
    u3.high.value = 0.4
    u3.execute(None)

    bank_multi_comp = OnlineSimulationBank()
    bank_multi_comp.simulator_or_net.value = ns3.network_set.value
    bank_multi_comp.prior.value = u3.prior.value
    bank_multi_comp.feature_pipeline.value = fp_multi
    bank_multi_comp.n_sims.value = 10
    bank_multi_comp.simulation_length.value = 10.0
    bank_multi_comp.monitors.value = mons_dup
    bank_multi_comp.seed.value = 7
    bank_multi_comp.execute(None)
    bank_multi = bank_multi_comp.simulation_bank.value

    tr_multi = TrainPosteriorCDE()
    tr_multi.prior.value = u3.prior.value
    tr_multi.simulation_bank.value = bank_multi
    tr_multi.estimator.value = "MAF"
    tr_multi.epochs.value = 3
    tr_multi.batch_size.value = 5
    tr_multi.patience.value = 0
    tr_multi.execute(None)

    ts_m0 = TimeSeriesRegion(
        connectivity=conn3,
        data=np.zeros((10, 1, 3, 1)),
        time=np.arange(10, dtype=np.float64),
        sample_period=1.0,
        title="Regions TemporalAverage",
    )
    ts_m1 = TimeSeriesRegion(
        connectivity=conn3,
        data=np.ones((5, 1, 3, 1)),
        time=np.arange(0, 10, 2, dtype=np.float64),
        sample_period=2.0,
        title="Regions TemporalAverage",
    )
    ts_m0.configure()
    ts_m1.configure()

    inf_multi = InferPosterior()
    inf_multi.posterior.value = tr_multi.posterior.value
    inf_multi.observed_data.value = [ts_m0, ts_m1]
    inf_multi.feature_pipeline.value = fp_multi
    inf_multi.n_samples.value = 15
    inf_multi.execute(None)
    assert inf_multi.samples.value.shape == (15, 1)
    assert np.all(np.isfinite(inf_multi.samples.value))


def test_sbi_audit_regressions(tmp_path, caplog):
    import logging

    # 1. CalibratePosterior filters dirty_bank via valid_mask, rejects all-invalid banks, and detects seed leakage
    prior2 = ProductPrior([BoxUniform([0.1], [1.0]), Normal(0.0, 0.5)], names=["a", "b"])
    fp2 = FeaturePipeline(["mean", "std"])
    rng = np.random.default_rng(17)
    th_train = prior2.sample(24, seed=17).astype(np.float32)
    x_train = np.column_stack([th_train[:, 0], th_train[:, 1]]) + 0.05 * rng.standard_normal((24, 2)).astype(np.float32)

    train_bank_no_fcfg = SimulationBank(
        theta=th_train,
        features=x_train,
        valid_mask=np.ones(24, dtype=bool),
        param_names=["a", "b"],
        feature_names=["mean", "std"],
        n_sims=24,
        n_valid=24,
        seed=17,
        feature_config={},
    )
    tr_fcfg = TrainPosteriorCDE()
    tr_fcfg.prior.value = prior2
    tr_fcfg.simulation_bank.value = train_bank_no_fcfg
    tr_fcfg.feature_pipeline.value = fp2
    tr_fcfg.estimator.value = "MAF"
    tr_fcfg.epochs.value = 4
    tr_fcfg.batch_size.value = 8
    tr_fcfg.patience.value = 0
    tr_fcfg.seed.value = 42  # distinct from bank.seed=17
    tr_fcfg.execute(None)
    post = tr_fcfg.posterior.value
    assert post.feature_config.get("features") == ["mean", "std"]
    assert post.training_metadata.get("bank_seed") == 17
    assert post.training_metadata.get("n_valid") == 24

    # Dirty calibration bank (discard_invalid=False style with NaN at row 0 & valid_mask[0]=False)
    th_cal = prior2.sample(10, seed=17).astype(np.float32)  # same seed=17, prefix subset n_sims=10 < 24
    x_cal = np.column_stack([th_cal[:, 0], th_cal[:, 1]]) + 0.05 * rng.standard_normal((10, 2)).astype(np.float32)
    x_cal[0, :] = np.nan
    vm_cal = np.ones(10, dtype=bool)
    vm_cal[0] = False
    dirty_cal_bank = SimulationBank(
        theta=th_cal,
        features=x_cal,
        valid_mask=vm_cal,
        param_names=["a", "b"],
        n_sims=10,
        n_valid=9,
        seed=17,
    )

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        cal_dirty = CalibratePosterior()
        cal_dirty.posterior.value = post
        cal_dirty.calibration_bank.value = dirty_cal_bank
        cal_dirty.n_posterior_samples.value = 20
        cal_dirty.execute(None)
    assert cal_dirty.calibration_report.value.n_calibration == 9
    assert any("matching training simulation seed" in r.getMessage() for r in caplog.records)

    # Online calibration with seed matching training bank_seed also warns
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        cal_online_leak = CalibratePosterior()
        cal_online_leak.posterior.value = post
        cal_online_leak.simulator_or_net.value = _toy_callable_sim
        cal_online_leak.prior.value = prior2
        cal_online_leak.n_calibration.value = 6
        cal_online_leak.n_posterior_samples.value = 15
        cal_online_leak.seed.value = 17
        cal_online_leak.execute(None)
    assert any("matches training simulation seed" in r.getMessage() for r in caplog.records)

    # All-invalid bank rejected cleanly
    all_bad_bank = SimulationBank(
        theta=th_cal,
        features=x_cal,
        valid_mask=np.zeros(10, dtype=bool),
        n_sims=10,
        n_valid=0,
        seed=88,
    )
    cal_all_bad = CalibratePosterior()
    cal_all_bad.posterior.value = post
    cal_all_bad.calibration_bank.value = all_bad_bank
    with pytest.raises(ValueError, match="zero valid"):
        cal_all_bad.execute(None)

    # 2. InferPosterior guards: observed_data="None"/"", invalid bank row, obs_idx>0 on 5D traces & 3D tokens, true_theta stale cleanup
    for bad_obs in ("None", ""):
        inf_none = InferPosterior()
        inf_none.posterior.value = post
        inf_none.observed_data.value = bad_obs
        with pytest.raises(ValueError, match="valid array"):
            inf_none.execute(None)

    inf_invalid_row = InferPosterior()
    inf_invalid_row.posterior.value = post
    inf_invalid_row.observed_data.value = dirty_cal_bank
    inf_invalid_row.obs_idx.value = 0
    with pytest.raises(ValueError, match="marked invalid"):
        inf_invalid_row.execute(None)

    # 5D simulation trace batch respects obs_idx > 0
    trace0 = _toy_callable_sim(np.array([0.2, -0.5]), seed=1)
    trace1 = _toy_callable_sim(np.array([0.9, 0.5]), seed=2)
    batch_5d = np.stack([trace0, trace1], axis=0)  # (2, 32, 1, 1, 1)
    inf_5d_0 = InferPosterior()
    inf_5d_0.posterior.value = post
    inf_5d_0.observed_data.value = batch_5d
    inf_5d_0.obs_idx.value = 0
    inf_5d_0.n_samples.value = 15
    inf_5d_0.compute_active_subspace.value = False
    inf_5d_0.execute(None)

    inf_5d_1 = InferPosterior()
    inf_5d_1.posterior.value = post
    inf_5d_1.observed_data.value = batch_5d
    inf_5d_1.obs_idx.value = 1
    inf_5d_1.n_samples.value = 15
    inf_5d_1.compute_active_subspace.value = False
    inf_5d_1.execute(None)
    assert not np.allclose(inf_5d_0.posterior_result.value.x_obs, inf_5d_1.posterior_result.value.x_obs)

    # true_theta="" / "None" and stale true_theta.npy cleanup on re-run
    out_inf = tmp_path / "stale_cleanup"
    inf_tt = InferPosterior()
    inf_tt.posterior.value = post
    inf_tt.x_obs.value = x_train[0]
    inf_tt.true_theta.value = th_train[0]
    inf_tt.n_samples.value = 15
    inf_tt.compute_active_subspace.value = False
    inf_tt.output_dir.value = str(out_inf)
    inf_tt.execute(None)
    assert (out_inf / "true_theta.npy").is_file()

    for empty_tt in ("", "None"):
        inf_clear = InferPosterior()
        inf_clear.posterior.value = post
        inf_clear.x_obs.value = x_train[0]
        inf_clear.true_theta.value = empty_tt
        inf_clear.n_samples.value = 15
        inf_clear.compute_active_subspace.value = False
        inf_clear.output_dir.value = str(out_inf)
        inf_clear.execute(None)
        assert not (out_inf / "true_theta.npy").exists()

    # 3. 3D token batch observed_data with obs_idx > 0 + cpp-trained posterior rejects runtime attn_bias even with backend='numpy'
    prior1 = ProductPrior([BoxUniform([0.1], [1.0])], names=["a"])
    th1 = prior1.sample(16, seed=3).astype(np.float32)
    x1 = th1[:, :, None] * np.ones((1, 4, 2), dtype=np.float32) + 0.05 * np.random.default_rng(3).standard_normal((16, 4, 2)).astype(np.float32)
    tok_b = SimulationBank(theta=th1, features=x1, param_names=["a"], feature_config={"token_shape": [4, 2]})

    tr_a = TrainPosteriorCDE()
    tr_a.prior.value = prior1
    tr_a.simulation_bank.value = tok_b
    tr_a.estimator.value = "AttnMAF"
    tr_a.hidden_dims.value = [8]
    tr_a.n_transforms.value = 1
    tr_a.attn_bias.value = np.zeros((4, 4))
    tr_a.estimator_kwargs.value = {"d_model": 8, "n_heads": 2, "enc_blocks": 1}
    tr_a.epochs.value = 3
    tr_a.batch_size.value = 8
    tr_a.patience.value = 0
    tr_a.execute(None)
    post_attn = tr_a.posterior.value

    inf_tok_batch = InferPosterior()
    inf_tok_batch.posterior.value = post_attn
    inf_tok_batch.observed_data.value = x1[:3]  # 3D token batch (3, 4, 2)
    inf_tok_batch.obs_idx.value = 2
    inf_tok_batch.n_samples.value = 15
    inf_tok_batch.compute_active_subspace.value = False
    inf_tok_batch.execute(None)
    np.testing.assert_allclose(inf_tok_batch.posterior_result.value.x_obs, x1[2], rtol=1e-5, atol=1e-5)

    if post_attn.backend_kind == "cpp":
        inf_bias_np_req = InferPosterior()
        inf_bias_np_req.posterior.value = post_attn
        inf_bias_np_req.observed_data.value = tok_b
        inf_bias_np_req.attn_bias.value = np.zeros((4, 4))
        inf_bias_np_req.backend.value = "numpy"
        with pytest.raises(ValueError, match="bake 'attn_bias' at fit time"):
            inf_bias_np_req.execute(None)

    # 4. FeaturePipelineConfig stringified SC weights + roisubset normalization
    class _StringWeightsConn:
        weights = "[[0.0, 0.2, 0.9], [0.2, 0.0, 0.4], [0.9, 0.4, 0.0]]"

    for sr_str in ("roisubset", "SpatialReduction.RoiSubset"):
        fp_str_w = FeaturePipelineConfig()
        fp_str_w.features.value = ["mean", "fc_sc_corr"]
        fp_str_w.connectivity.value = _StringWeightsConn()
        fp_str_w.spatial_reduction.value = sr_str
        fp_str_w.roi_indices.value = [0, 2]
        fp_str_w.execute(None)
        np.testing.assert_allclose(fp_str_w.feature_pipeline.value.sc_tril, [0.9])

    # 5. TrainPosteriorCDE AttnMAF bank-mode falls back cleanly on flattened 2D banks without token_shape
    x1_2d = x1.reshape(16, -1)
    flat_bank = SimulationBank(
        theta=th1,
        features=x1_2d,
        param_names=["a"],
        feature_config={"features": ["mean", "std"]},
    )
    tr_a_2d = TrainPosteriorCDE()
    tr_a_2d.prior.value = prior1
    tr_a_2d.simulation_bank.value = flat_bank
    tr_a_2d.estimator.value = "AttnMAF"
    tr_a_2d.hidden_dims.value = [8]
    tr_a_2d.n_transforms.value = 1
    tr_a_2d.estimator_kwargs.value = {"d_model": 8, "n_heads": 2, "enc_blocks": 1}
    tr_a_2d.epochs.value = 2
    tr_a_2d.batch_size.value = 8
    tr_a_2d.patience.value = 0
    tr_a_2d.execute(None)
    assert tr_a_2d.posterior.value is not None
    assert tr_a_2d.posterior.value.estimator_kind == "AttnMAF"
    assert tr_a_2d.posterior.value.training_metadata["n_valid"] == 16
    from tvb.inference.npe import NPE as _NPE
    assert _NPE.from_datatype(tr_a_2d.posterior.value).sample(x1_2d[0], n_samples=4, seed=0).shape == (4, 1)


def test_sbi_hardening_helpers_priors_and_features(tmp_path):
    from xai_components.xai_tvb_sbi._common import (
        parse_optional_array,
        parse_optional_bool,
        parse_optional_literal,
        parse_optional_str_or_list,
    )
    from xai_components.xai_tvb_sbi.features import _extract_sc_tril, _has_feature
    from xai_components.xai_tvb_sbi.inference_components import _normalize_monitors

    # 1. _common helpers: optional literal/bool, bool rejection, 0d ndarray, HPC empty stem
    assert parse_optional_literal(None) is None
    assert parse_optional_literal("") is None
    assert parse_optional_literal("None") is None
    assert parse_optional_literal("'None'") is None
    assert parse_optional_literal("[1, 2]") == [1, 2]

    assert parse_optional_bool(None, default=True) is True
    assert parse_optional_bool("", default=True) is True
    assert parse_optional_bool("None", default=False) is False
    assert parse_optional_bool("false", default=True) is False
    assert parse_optional_bool("0", default=True) is False
    assert parse_optional_bool("yes", default=False) is True
    with pytest.raises(ValueError):
        parse_optional_bool("not_a_bool", default=False)

    for bad_bool in (True, np.bool_(False), [True, False], [1.0, True], np.array([True, False])):
        with pytest.raises(ValueError, match="Boolean"):
            parse_optional_array(bad_bool, dtype=np.float64)
    np.testing.assert_array_equal(
        parse_optional_array([True, False], dtype=bool), np.array([True, False], dtype=bool)
    )

    assert parse_optional_str_or_list("") is None
    assert parse_optional_str_or_list("None") is None
    assert parse_optional_str_or_list(np.array("a")) == ["a"]
    assert parse_optional_str_or_list("np.array([0, 2])") == [0, 2]

    ctx_hpc_empty = {"args": Namespace(is_hpc_launch=True, xircuits_filename="")}
    assert resolve_sbi_output_dir(None, ctx_hpc_empty) is None

    # 2. _normalize_monitors handles None, "", "None", [] and validates Monitor items
    assert _normalize_monitors(None) is None
    assert _normalize_monitors("") is None
    assert _normalize_monitors("None") is None
    assert _normalize_monitors([]) is None
    with pytest.raises(ValueError, match="Monitor"):
        _normalize_monitors(["not_a_monitor"])
    with pytest.raises(ValueError, match="Monitor"):
        _normalize_monitors("TemporalAverage")

    # 3. NormalPrior with low="" / "None" produces unbounded Normal cleanly; prior validations
    for empty_bound in ("", "None"):
        n_unb = NormalPrior()
        n_unb.mu.value = 0.2
        n_unb.sigma.value = 0.1
        n_unb.low.value = empty_bound
        n_unb.high.value = empty_bound
        n_unb.execute(None)
        assert isinstance(n_unb.prior.value, Normal)

    n_half = NormalPrior()
    n_half.mu.value = 0.2
    n_half.sigma.value = 0.1
    n_half.low.value = 0.0
    n_half.high.value = "None"
    with pytest.raises(ValueError, match="both 'low' and 'high'"):
        n_half.execute(None)

    u_bad_ord = UniformPrior()
    u_bad_ord.low.value = 1.0
    u_bad_ord.high.value = 0.5
    with pytest.raises(ValueError, match="low < high"):
        u_bad_ord.execute(None)

    u_bad_2d = UniformPrior()
    u_bad_2d.low.value = [[0.0, 0.1]]
    u_bad_2d.high.value = [[1.0, 1.1]]
    with pytest.raises(ValueError, match="1D"):
        u_bad_2d.execute(None)

    g_bad_neg = GammaPrior()
    g_bad_neg.shape.value = -1.0
    g_bad_neg.rate.value = 1.0
    with pytest.raises(ValueError, match="strictly positive"):
        g_bad_neg.execute(None)

    ln_bad_sig = LogNormalPrior()
    ln_bad_sig.mu.value = 0.0
    ln_bad_sig.sigma.value = 0.0
    with pytest.raises(ValueError, match="strictly positive"):
        ln_bad_sig.execute(None)

    # 4. ProductPriorConfig with bare transforms="identity" and ""/"None"
    u0 = BoxUniform([0.0], [1.0], names=["a"])
    u1 = BoxUniform([0.0], [1.0], names=["b"])
    pp_id = ProductPriorConfig()
    pp_id.priors.value = [u0, u1]
    pp_id.transforms.value = "identity"
    pp_id.execute(None)
    assert pp_id.product_prior.value.transforms == ["identity", "identity"]

    for empty_tr in ("", "None"):
        pp_empty = ProductPriorConfig()
        pp_empty.priors.value = [u0]
        pp_empty.transforms.value = empty_tr
        pp_empty.execute(None)
        assert isinstance(pp_empty.product_prior.value, ProductPrior)

    # 5. FeaturePipelineConfig with SpatialReduction.ROI_SUBSET & scalar roi_indices=0
    assert _has_feature({"m0": {"mean", "fc_sc_corr"}}, "fc_sc_corr") is True
    assert _has_feature({"m0": np.array(["mean", "fc_sc_corr"])}, "fc_sc_corr") is True

    w3 = np.array([[0.0, 0.2, 0.9], [0.2, 0.0, 0.4], [0.9, 0.4, 0.0]], dtype=np.float64)
    conn3 = Connectivity(
        weights=w3,
        tract_lengths=np.ones((3, 3)),
        region_labels=np.array(["R0", "R1", "R2"]),
        centres=np.zeros((3, 3)),
    )
    conn3.configure()

    import tvb.inference.features_pipeline as _fp_mod

    sr_enum = getattr(_fp_mod, "SpatialReduction", None)
    sr_val = sr_enum.ROI_SUBSET if sr_enum is not None else "roi_subset"

    fp_sr = FeaturePipelineConfig()
    fp_sr.features.value = ["mean", "fc_sc_corr"]
    fp_sr.connectivity.value = conn3
    fp_sr.spatial_reduction.value = sr_val
    fp_sr.roi_indices.value = [0, 2]
    fp_sr.nan_fill_value.value = "None"
    fp_sr.execute(None)
    np.testing.assert_allclose(fp_sr.feature_pipeline.value.sc_tril, [0.9])
    np.testing.assert_allclose(_extract_sc_tril(conn3, "SpatialReduction.ROI_SUBSET", [0, 2]), [0.9])

    for scalar_roi in (0, "0"):
        fp_r0 = FeaturePipelineConfig()
        fp_r0.features.value = ["mean", "std"]
        fp_r0.spatial_reduction.value = "roi_subset"
        fp_r0.roi_indices.value = scalar_roi
        fp_r0.execute(None)
        assert list(fp_r0.feature_pipeline.value.roi_indices) == [0]
        feats_r0 = fp_r0.feature_pipeline.value.transform(np.zeros((1, 16, 1, 3, 1)), fs=100.0)
        assert np.all(np.isfinite(feats_r0))

    with pytest.raises(ValueError, match="at least 2 regions"):
        _extract_sc_tril(np.array([[0.0]]), None, None)
    with pytest.raises(ValueError, match="finite"):
        _extract_sc_tril(np.array([[0.0, np.nan], [np.nan, 0.0]]), None, None)
    with pytest.raises(ValueError, match="booleans"):
        _extract_sc_tril(w3, "roi_subset", [True, False])


def test_sbi_hardening_calibration_inference_and_numpy_attn_bias(tmp_path, caplog):
    import logging

    # 1. CalibratePosterior inline mode with backend="numpy" on Mosaic NetworkSet
    net, _conn = _make_2node_network()
    prior_m = ProductPrior([BoxUniform([0.2], [0.4])], names=["ctx.a"])
    fp_m = FeaturePipeline(["mean", "std"])

    bank_m = OnlineSimulationBank()
    bank_m.simulator_or_net.value = net
    bank_m.prior.value = prior_m
    bank_m.feature_pipeline.value = fp_m
    bank_m.n_sims.value = 12
    bank_m.simulation_length.value = 10.0
    bank_m.monitors.value = [TemporalAverage(period=1.0)]
    bank_m.seed.value = 19
    bank_m.execute(None)

    tr_np = TrainPosteriorCDE()
    tr_np.prior.value = prior_m
    tr_np.simulation_bank.value = bank_m.simulation_bank.value
    tr_np.feature_pipeline.value = fp_m
    tr_np.estimator.value = "MAF"
    tr_np.hidden_dims.value = 12
    tr_np.n_transforms.value = 1
    tr_np.epochs.value = 3
    tr_np.batch_size.value = 8
    tr_np.patience.value = 0
    tr_np.backend.value = "numpy"
    tr_np.execute(None)
    post_np = tr_np.posterior.value
    assert post_np is not None
    assert post_np.backend_kind == "numpy"

    cal_inline_np = CalibratePosterior()
    cal_inline_np.posterior.value = post_np
    cal_inline_np.simulator_or_net.value = net
    cal_inline_np.prior.value = prior_m
    cal_inline_np.feature_pipeline.value = fp_m
    cal_inline_np.n_calibration.value = 4
    cal_inline_np.n_posterior_samples.value = 15
    cal_inline_np.simulation_length.value = 10.0
    cal_inline_np.monitors.value = [TemporalAverage(period=1.0)]
    cal_inline_np.backend.value = "numpy"
    cal_inline_np.execute(None)
    assert cal_inline_np.calibration_report.value.n_calibration == 4

    # 2. bank.seed=None seed-leakage fallback + bank_gid warning + explicit cal / levels validation
    prior2 = ProductPrior([BoxUniform([0.1], [1.0]), Normal(0.0, 0.5)], names=["a", "b"])
    rng = np.random.default_rng(77)
    th2 = prior2.sample(16, seed=77).astype(np.float32)
    x2 = np.column_stack([th2[:, 0], th2[:, 1]]) + 0.05 * rng.standard_normal((16, 2)).astype(np.float32)
    bank_noseed = SimulationBank(
        theta=th2,
        features=x2,
        param_names=["a", "b"],
        feature_names=["mean", "std"],
        seed=None,
    )
    tr_ns = TrainPosteriorCDE()
    tr_ns.prior.value = prior2
    tr_ns.simulation_bank.value = bank_noseed
    tr_ns.estimator.value = "MAF"
    tr_ns.epochs.value = 3
    tr_ns.batch_size.value = 8
    tr_ns.patience.value = 0
    tr_ns.seed.value = 77
    tr_ns.execute(None)
    post_ns = tr_ns.posterior.value
    assert post_ns.training_metadata["bank_seed"] is None
    assert post_ns.training_metadata["seed"] == 77
    assert post_ns.training_metadata["bank_gid"] == str(bank_noseed.gid)

    # Same bank instance triggers bank_gid warning even with seed=None
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        cal_same_gid = CalibratePosterior()
        cal_same_gid.posterior.value = post_ns
        cal_same_gid.calibration_bank.value = bank_noseed
        cal_same_gid.n_posterior_samples.value = 15
        cal_same_gid.execute(None)
    assert any("same gid" in r.getMessage() for r in caplog.records)

    # Distinct bank with seed=77 triggers fallback seed-leakage warning against training_metadata["seed"]
    other_bank_same_seed = SimulationBank(
        theta=th2[:8],
        features=x2[:8],
        param_names=["a", "b"],
        feature_names=["mean", "std"],
        seed=77,
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        cal_fallback_seed = CalibratePosterior()
        cal_fallback_seed.posterior.value = post_ns
        cal_fallback_seed.calibration_bank.value = other_bank_same_seed
        cal_fallback_seed.n_posterior_samples.value = 15
        cal_fallback_seed.execute(None)
    assert any("matching training simulation seed" in r.getMessage() for r in caplog.records)

    # Half-specified explicit (theta_cal, None) and scalar/invalid levels rejected
    cal_half = CalibratePosterior()
    cal_half.posterior.value = post_ns
    cal_half.theta_cal.value = th2[:4]
    with pytest.raises(ValueError, match="both 'theta_cal' and 'x_cal'"):
        cal_half.execute(None)

    for bad_levels in (0.9, [], [0.0, 0.5], [1.2]):
        cal_bad_lv = CalibratePosterior()
        cal_bad_lv.posterior.value = post_ns
        cal_bad_lv.calibration_bank.value = other_bank_same_seed
        cal_bad_lv.levels.value = bad_levels
        with pytest.raises(ValueError, match="levels"):
            cal_bad_lv.execute(None)

    # 3. InferPosterior slices 2D true_theta with obs_idx and validates bounds
    out_2d = tmp_path / "tt_2d"
    inf_2d = InferPosterior()
    inf_2d.posterior.value = post_ns
    inf_2d.observed_data.value = other_bank_same_seed
    inf_2d.obs_idx.value = 3
    inf_2d.true_theta.value = th2[:8]
    inf_2d.n_samples.value = 20
    inf_2d.compute_active_subspace.value = "false"
    inf_2d.output_dir.value = str(out_2d)
    inf_2d.execute(None)
    saved_tt = np.load(out_2d / "true_theta.npy")
    np.testing.assert_allclose(saved_tt, th2[3], rtol=1e-5, atol=1e-5)

    inf_2d_oob = InferPosterior()
    inf_2d_oob.posterior.value = post_ns
    inf_2d_oob.x_obs.value = x2[0]
    inf_2d_oob.obs_idx.value = 5
    inf_2d_oob.true_theta.value = th2[:2]
    with pytest.raises(IndexError, match="true_theta"):
        inf_2d_oob.execute(None)

    # 4. Happy-path runtime attn_bias on backend="numpy" trained AttnMAF (with backend="auto")
    prior1 = ProductPrior([BoxUniform([0.1], [1.0])], names=["a"])
    th1 = prior1.sample(16, seed=5).astype(np.float32)
    x1 = (
        th1[:, :, None] * np.ones((1, 4, 2), dtype=np.float32)
        + 0.05 * np.random.default_rng(5).standard_normal((16, 4, 2)).astype(np.float32)
    )
    tok_bank = SimulationBank(
        theta=th1,
        features=x1,
        param_names=["a"],
        feature_config={"token_shape": [4, 2]},
    )
    tr_attn_np = TrainPosteriorCDE()
    tr_attn_np.prior.value = prior1
    tr_attn_np.simulation_bank.value = tok_bank
    tr_attn_np.estimator.value = "AttnMAF"
    tr_attn_np.hidden_dims.value = [8]
    tr_attn_np.n_transforms.value = 1
    tr_attn_np.attn_bias.value = np.zeros((4, 4))
    tr_attn_np.estimator_kwargs.value = {"d_model": 8, "n_heads": 2, "enc_blocks": 1}
    tr_attn_np.epochs.value = 3
    tr_attn_np.batch_size.value = 8
    tr_attn_np.patience.value = 0
    tr_attn_np.backend.value = "numpy"
    tr_attn_np.execute(None)
    post_attn_np = tr_attn_np.posterior.value
    assert post_attn_np.backend_kind == "numpy"

    runtime_bias = np.full((4, 4), 0.1, dtype=np.float64)
    inf_bias_np = InferPosterior()
    inf_bias_np.posterior.value = post_attn_np
    inf_bias_np.observed_data.value = tok_bank
    inf_bias_np.obs_idx.value = 1
    inf_bias_np.attn_bias.value = runtime_bias
    inf_bias_np.backend.value = "auto"
    inf_bias_np.n_samples.value = 20
    inf_bias_np.compute_active_subspace.value = False
    inf_bias_np.execute(None)
    assert inf_bias_np.samples.value.shape == (20, 1)
    assert np.all(np.isfinite(inf_bias_np.samples.value))

    cal_bias_np = CalibratePosterior()
    cal_bias_np.posterior.value = post_attn_np
    cal_bias_np.calibration_bank.value = SimulationBank(
        theta=th1[:6],
        features=x1[:6],
        param_names=["a"],
        feature_config={"token_shape": [4, 2]},
        seed=999,
    )
    cal_bias_np.attn_bias.value = runtime_bias
    cal_bias_np.backend.value = "auto"
    cal_bias_np.n_posterior_samples.value = 12
    cal_bias_np.execute(None)
    assert cal_bias_np.calibration_report.value.n_calibration == 6
