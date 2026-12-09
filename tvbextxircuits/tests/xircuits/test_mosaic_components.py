# -*- coding: utf-8 -*-
#
# "TheVirtualBrain - Widgets" package
#
# (c) 2022-2026, TVB Widgets Team
#

import numpy as np
import pytest
import scipy.sparse as sp
from tvb.basic.neotraits.api import HasTraits, NArray
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.equations import PulseTrain
from tvb.datatypes.patterns import StimuliRegion
from tvb.datatypes.time_series import TimeSeries, TimeSeriesRegion
from tvb.simulator.coupling import Linear as ClassicLinear
from tvb.simulator.integrators import HeunDeterministic, HeunStochastic
from tvb.simulator.models.oscillator import Generic2dOscillator
from tvb.simulator.models.stefanescu_jirsa import ReducedSetFitzHughNagumo
from tvb.simulator.models.wong_wang import ReducedWongWang
from tvb.simulator.monitors import ProgressLogger, Raw, TemporalAverage
from tvb.simulator.mosaic import InterProjection, IntraProjection, NetworkSet, Stim, Subnetwork
from tvb.simulator.mosaic.coupling import Linear as MosaicLinear
from tvb.simulator.noise import Additive

from xai_components.base import InArg
from xai_components.utils import parse_array_literal, set_values
from xai_components.xai_tvb_mosaic import (
    MosaicInterProjection,
    MosaicIntraProjection,
    MosaicNetworkSet,
    MosaicSimulator,
    MosaicSubnetwork,
    MosaicSweep,
)
from xai_components.xai_tvb_mosaic.simulator import _cpp_backend_available


def _make_small_connectivity(n_nodes=4):
    weights = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    lengths = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    for i in range(n_nodes):
        j = (i + 1) % n_nodes
        weights[i, j] = 0.25
        weights[j, i] = 0.25
        lengths[i, j] = 5.0
        lengths[j, i] = 5.0
    conn = Connectivity(
        weights=weights,
        tract_lengths=lengths,
        region_labels=np.array([f"R{i}" for i in range(n_nodes)]),
        centres=np.zeros((n_nodes, 3), dtype=np.float64),
        speed=np.array([5.0]),
    )
    conn.configure()
    return conn


def _make_two_node_stimulus(conn_nodes=2):
    temporal = PulseTrain()
    temporal.parameters["onset"] = 1.0
    temporal.parameters["T"] = 10.0
    temporal.parameters["tau"] = 2.0
    temporal.parameters["amp"] = 0.5
    w = np.zeros(conn_nodes, dtype=np.float64)
    w[0] = 1.0
    return StimuliRegion.from_weights(weight=w, temporal=temporal)


def test_parse_array_literal_and_set_values_1d_compat_vs_2d_preservation():
    # Reject arbitrary eval expressions
    with pytest.raises(ValueError):
        parse_array_literal("__import__('os').getcwd()")

    # 1D model NArray traits retain backward-compatible (1,) flattening of (1, 1)
    class Dummy1DComponent:
        def __init__(self, val):
            self.a = InArg(val)
            self.b = InArg(0.087)
            self.d = InArg(16.0)
            self.gamma = InArg(0.641)
            self.tau_s = InArg(100.0)
            self.w = InArg(0.9)
            self.J_N = InArg(0.2609)
            self.I_o = InArg(0.3)
            self.sigma_noise = InArg(1e-9)
            self.variables_of_interest = InArg(["S"])

    for raw_a in (0.5, [0.5], np.array([[0.5]]), "numpy.array([[0.5]])"):
        rww = ReducedWongWang()
        set_values(Dummy1DComponent(raw_a), rww)
        assert rww.a.shape == (1,)
        assert np.isclose(rww.a[0], 0.5)

    # 2D mode_map on InterProjection strictly preserves (1, 1)
    class DummyModeMapComp:
        def __init__(self, mm):
            self.mode_map = InArg(mm)

    for raw_mm in (
        np.array([[1]], dtype=np.int_),
        np.array([[1.0]], dtype=np.float64),
        [[1]],
        "[[1]]",
        "numpy.array([[1]])",
        "np.array([[1.0]])",
    ):
        proj = InterProjection()
        set_values(DummyModeMapComp(raw_mm), proj)
        assert proj.mode_map.shape == (1, 1)
        assert proj.mode_map[0, 0] == 1

    # Generic HasTraits with preserve_2d_attrs and ndim == 2 NArray
    class Custom2D(HasTraits):
        mat = NArray(dtype=np.float64, required=False, default=None)
        explicit_2d = NArray(dtype=np.float64, dim_names=("r", "c"), required=False, default=None)

    class DummyCustomComp:
        def __init__(self):
            self.mat = InArg("numpy.array([[2.5]])")
            self.explicit_2d = InArg([[3.25]])

    obj = Custom2D()
    set_values(DummyCustomComp(), obj, preserve_2d_attrs=("mat",))
    assert obj.mat.shape == (1, 1)
    assert obj.mat.dtype == np.float64
    assert obj.mat[0, 0] == pytest.approx(2.5)
    assert obj.explicit_2d.shape == (1, 1)
    assert obj.explicit_2d[0, 0] == pytest.approx(3.25)


def test_mosaic_subnetwork_defaults_stimuli_and_chaining():
    comp = MosaicSubnetwork()
    assert comp.name.value == "subnet_0"
    assert comp.nnodes.value is None

    with pytest.raises(ValueError, match="model"):
        comp.execute(None)

    pattern = _make_two_node_stimulus(2)
    stim_obj = Stim(stimulus=pattern, target_cvar=np.array([0]), projection_scale=1.5)
    stim_inputs = [
        stim_obj,
        (pattern, 0, 2.0),
        {"stimulus": pattern, "target_cvar": "S", "projection_scale": 0.5},
    ]
    prev_list = []

    comp.name.value = "ctx"
    comp.model.value = ReducedWongWang()
    comp.nnodes.value = 2
    comp.node_indices.value = [0, 1]
    comp.monitors.value = [TemporalAverage(period=1.0)]
    comp.stimuli.value = stim_inputs
    comp.previous_subnets.value = prev_list
    comp.execute(None)

    sn = comp.subnetwork.value
    assert isinstance(sn, Subnetwork)
    assert sn.name == "ctx"
    assert sn.nnodes == 2
    assert isinstance(sn.scheme, HeunDeterministic)
    assert np.isclose(sn.scheme.dt, 0.1)
    assert len(sn.monitors) == 1
    assert len(sn.stimuli) == 3
    # Caller inputs were not mutated
    assert stim_obj.target is None
    assert len(stim_inputs) == 3
    assert prev_list == []
    assert comp.subnets_list.value == [sn]


def test_mosaic_intra_projection_dense_and_named_cvar():
    intra_comp = MosaicIntraProjection()
    intra_comp.source_cvar.value = "S"
    intra_comp.target_cvar.value = "S"
    intra_comp.weights.value = [[0.0, 0.4], [0.4, 0.0]]
    intra_comp.lengths.value = np.array([[0.0, 1.0], [1.0, 0.0]])
    intra_comp.cv.value = 5.0
    intra_comp.dt.value = 0.1
    intra_comp.scale.value = 0.8
    prev = []
    intra_comp.previous_projections.value = prev
    intra_comp.execute(None)

    proj = intra_comp.intraProjection.value
    assert isinstance(proj, IntraProjection)
    assert sp.isspmatrix_csr(proj.weights)
    assert sp.isspmatrix_csr(proj.lengths)
    assert prev == []
    assert intra_comp.projections_list.value == [proj]

    # Attach to MosaicSubnetwork and verify deferred string cvar resolves cleanly
    sn_comp = MosaicSubnetwork()
    sn_comp.name.value = "s_intra"
    sn_comp.model.value = ReducedWongWang()
    sn_comp.nnodes.value = 2
    sn_comp.projections.value = [proj]
    sn_comp.execute(None)
    assert np.array_equal(sn_comp.subnetwork.value.projections[0].source_cvar, np.array([0]))
    assert np.array_equal(sn_comp.subnetwork.value.projections[0].target_cvar, np.array([0]))


@pytest.mark.parametrize(
    "mode_map_input",
    [
        np.array([[1]], dtype=np.int_),
        np.array([[1.0]], dtype=np.float64),
        [[1]],
        "[[1]]",
        "numpy.array([[1.0]])",
    ],
)
def test_mosaic_inter_projection_preserves_1x1_mode_map(mode_map_input):
    src_comp = MosaicSubnetwork()
    src_comp.name.value = "src"
    src_comp.model.value = ReducedWongWang()
    src_comp.nnodes.value = 2
    src_comp.execute(None)

    tgt_comp = MosaicSubnetwork()
    tgt_comp.name.value = "tgt"
    tgt_comp.model.value = Generic2dOscillator()
    tgt_comp.nnodes.value = 2
    tgt_comp.execute(None)

    inter_comp = MosaicInterProjection()
    inter_comp.source.value = src_comp.subnetwork.value
    inter_comp.target.value = tgt_comp.subnetwork.value
    inter_comp.source_cvar.value = "S"
    inter_comp.target_cvar.value = "V"
    inter_comp.mode_map.value = mode_map_input
    inter_comp.weights.value = [[0.2, 0.0], [0.0, 0.2]]
    inter_comp.cfun.value = ClassicLinear(a=np.array([0.5]))
    inter_comp.execute(None)

    proj = inter_comp.interProjection.value
    assert isinstance(proj, InterProjection)
    assert proj.mode_map.shape == (1, 1)
    assert proj.mode_map[0, 0] == 1
    assert sp.isspmatrix_csr(proj.weights)


def test_mosaic_inter_projection_rejects_fractional_mode_map():
    src_comp = MosaicSubnetwork()
    src_comp.name.value = "src"
    src_comp.model.value = ReducedWongWang()
    src_comp.execute(None)

    tgt_comp = MosaicSubnetwork()
    tgt_comp.name.value = "tgt"
    tgt_comp.model.value = ReducedWongWang()
    tgt_comp.execute(None)

    inter_comp = MosaicInterProjection()
    inter_comp.source.value = src_comp.subnetwork.value
    inter_comp.target.value = tgt_comp.subnetwork.value
    inter_comp.mode_map.value = [[0.5]]
    inter_comp.weights.value = [[0.1]]
    with pytest.raises(ValueError, match="integer-valued"):
        inter_comp.execute(None)


def test_mosaic_network_set_manual_and_from_connectivity():
    conn = _make_small_connectivity(4)

    sn0_comp = MosaicSubnetwork()
    sn0_comp.name.value = "ctx_a"
    sn0_comp.model.value = ReducedWongWang()
    sn0_comp.nnodes.value = 2
    sn0_comp.node_indices.value = [0, 1]
    sn0_comp.execute(None)

    sn1_comp = MosaicSubnetwork()
    sn1_comp.name.value = "ctx_b"
    sn1_comp.model.value = ReducedWongWang()
    sn1_comp.nnodes.value = 2
    sn1_comp.node_indices.value = [2, 3]
    sn1_comp.previous_subnets.value = sn0_comp.subnets_list.value
    sn1_comp.execute(None)

    # from_connectivity path
    ns_conn_comp = MosaicNetworkSet()
    ns_conn_comp.subnets.value = sn1_comp.subnets_list.value
    ns_conn_comp.connectivity.value = conn
    ns_conn_comp.inter_coupling.value = MosaicLinear(a=0.3, b=0.0)
    ns_conn_comp.execute(None)

    ns_conn = ns_conn_comp.network_set.value
    assert isinstance(ns_conn, NetworkSet)
    assert len(ns_conn.subnets) == 2
    assert len(ns_conn.projections) > 0
    assert isinstance(ns_conn_comp.sweep_params.value, list)
    assert "ctx_a.a" in ns_conn_comp.sweep_params.value
    assert "coupling_scale" in ns_conn_comp.sweep_params.value

    # Manual path
    inter_comp = MosaicInterProjection()
    inter_comp.source.value = sn0_comp.subnetwork.value
    inter_comp.target.value = sn1_comp.subnetwork.value
    inter_comp.weights.value = [[0.1, 0.0], [0.0, 0.1]]
    inter_comp.mode_map.value = [[1]]
    inter_comp.execute(None)

    ns_manual_comp = MosaicNetworkSet()
    ns_manual_comp.subnets.value = [sn0_comp.subnetwork.value, sn1_comp.subnetwork.value]
    ns_manual_comp.projections.value = inter_comp.projections_list.value
    ns_manual_comp.execute(None)
    assert len(ns_manual_comp.network_set.value.projections) == 1


@pytest.mark.parametrize("backend_choice", ["python", "cpp"])
def test_mosaic_simulator_backends_and_timeseries_types(backend_choice):
    if backend_choice == "cpp" and not _cpp_backend_available():
        pytest.skip("C++ Mosaic backend is not available")
    conn = _make_small_connectivity(2)

    sn_comp = MosaicSubnetwork()
    sn_comp.name.value = "ctx"
    sn_comp.model.value = ReducedWongWang()
    sn_comp.nnodes.value = 2
    sn_comp.node_indices.value = [0, 1]
    sn_comp.execute(None)

    ns_comp = MosaicNetworkSet()
    ns_comp.subnets.value = [sn_comp.subnetwork.value]
    ns_comp.connectivity.value = conn
    ns_comp.execute(None)

    # Matching connectivity produces TimeSeriesRegion
    sim_comp = MosaicSimulator()
    sim_comp.network_set.value = ns_comp.network_set.value
    sim_comp.simulation_length.value = 5.0
    sim_comp.backend.value = backend_choice
    sim_comp.rng_mode.value = "auto"
    sim_comp.connectivity.value = conn
    sim_comp.execute(None)

    assert len(sim_comp.results.value) == 1
    assert len(sim_comp.time_series_list.value) == 1
    ts = sim_comp.time_series_list.value[0]
    assert isinstance(ts, TimeSeriesRegion)
    assert ts.data.shape[2] == 2

    # Mismatched connectivity falls back to TimeSeries; run_simulation=False skips run
    mismatched_conn = _make_small_connectivity(4)
    sim_no_match = MosaicSimulator()
    sim_no_match.network_set.value = ns_comp.network_set.value
    sim_no_match.monitors.value = [Raw()]
    sim_no_match.simulation_length.value = 2.0
    sim_no_match.backend.value = "auto"
    sim_no_match.connectivity.value = mismatched_conn
    sim_no_match.execute(None)
    assert type(sim_no_match.time_series_list.value[0]) is TimeSeries

    sim_skip = MosaicSimulator()
    sim_skip.network_set.value = ns_comp.network_set.value
    sim_skip.simulation_length.value = 2.0
    sim_skip.run_simulation.value = False
    sim_skip.execute(None)
    assert sim_skip.results.value == []
    assert sim_skip.time_series_list.value == []


def test_mosaic_sweep_paired_grid_features_and_python_fallback(monkeypatch):
    conn = _make_small_connectivity(2)
    sn_comp = MosaicSubnetwork()
    sn_comp.name.value = "ctx"
    sn_comp.model.value = ReducedWongWang()
    sn_comp.nnodes.value = 2
    sn_comp.node_indices.value = [0, 1]
    sn_comp.execute(None)

    ns_comp = MosaicNetworkSet()
    ns_comp.subnets.value = [sn_comp.subnetwork.value]
    ns_comp.connectivity.value = conn
    ns_comp.inter_coupling.value = MosaicLinear(a=0.2, b=0.0)
    ns_comp.execute(None)
    net = ns_comp.network_set.value

    # Paired sweep computing nstep from simulation_length
    sw_paired = MosaicSweep()
    sw_paired.network_set.value = net
    sw_paired.sweeps.value = {"ctx.a": [0.25, 0.30, 0.35]}
    sw_paired.simulation_length.value = 2.0
    sw_paired.features.value = ["mean", "std"]
    sw_paired.workers.value = 1
    sw_paired.execute(None)
    assert sw_paired.sweep_values.value.shape == (3, 1)
    assert "mean" in sw_paired.features_table.value
    assert sw_paired.features_table.value["mean"].shape == (3, 2)

    # Cartesian grid sweep
    sw_grid = MosaicSweep()
    sw_grid.network_set.value = net
    sw_grid.sweeps.value = {"ctx.a": [0.25, 0.30], "ctx.I_o": [0.2, 0.3, 0.4]}
    sw_grid.nstep.value = 10
    sw_grid.grid.value = True
    sw_grid.workers.value = 1
    sw_grid.execute(None)
    assert sw_grid.sweep_values.value.shape == (6, 2)
    assert sw_grid.features_table.value is None

    # Python fallback path when C++ notebook.sweep raises ImportError
    import tvb.simulator.backend.cpp.notebook as cpp_nb

    def _raise_import(*args, **kwargs):
        raise ImportError("mock missing _cpp")

    monkeypatch.setattr(cpp_nb, "sweep", _raise_import)

    sw_py = MosaicSweep()
    sw_py.network_set.value = net
    sw_py.sweeps.value = {"ctx.a": [0.25, 0.30]}
    sw_py.nstep.value = 10
    sw_py.features.value = ["mean", "std"]
    sw_py.execute(None)
    assert sw_py.sweep_result.value.backend == "python"
    assert sw_py.sweep_values.value.shape == (2, 1)
    assert sw_py.features_table.value["mean"].shape == (2, 2)


def test_mosaic_multimode_inter_projection_and_simulator():
    src = MosaicSubnetwork()
    src.name.value = "fhn_src"
    src.model.value = ReducedSetFitzHughNagumo()
    src.nnodes.value = 2
    src.execute(None)

    tgt = MosaicSubnetwork()
    tgt.name.value = "fhn_tgt"
    tgt.model.value = ReducedSetFitzHughNagumo()
    tgt.nnodes.value = 2
    tgt.execute(None)

    inter = MosaicInterProjection()
    inter.source.value = src.subnetwork.value
    inter.target.value = tgt.subnetwork.value
    inter.source_cvar.value = "xi"
    inter.target_cvar.value = "xi"
    inter.mode_map.value = "numpy.eye(3, dtype=int)"
    inter.weights.value = [[0.0, 0.1], [0.1, 0.0]]
    inter.execute(None)

    assert inter.interProjection.value.mode_map.shape == (3, 3)

    ns = MosaicNetworkSet()
    ns.subnets.value = [src.subnetwork.value, tgt.subnetwork.value]
    ns.projections.value = inter.projections_list.value
    ns.execute(None)

    if not _cpp_backend_available():
        pytest.skip("C++ Mosaic backend is not available")

    sim = MosaicSimulator()
    sim.network_set.value = ns.network_set.value
    sim.monitors.value = [Raw()]
    sim.simulation_length.value = 1.0
    sim.backend.value = "cpp"
    sim.execute(None)
    assert len(sim.results.value) == 1
    assert len(sim.time_series_list.value) == 1


def test_mosaic_review_regressions(monkeypatch):
    from xai_components.xai_tvb_mosaic import _helpers as mh
    from xai_components.xai_tvb_mosaic import simulator as msim_mod

    # 1. ast.Dict unpacking rejected cleanly; parse_cvar_spec rejects bool & malformed ++0, handles np.array
    with pytest.raises(ValueError, match="unpacking"):
        parse_array_literal("{**{'a': 1}}")
    with pytest.raises(TypeError, match="boolean"):
        mh.parse_cvar_spec(True)
    with pytest.raises(ValueError, match="Malformed"):
        mh.parse_cvar_spec("++0")
    assert np.array_equal(mh.parse_cvar_spec("numpy.array([0])"), np.array([0]))

    # 2. Integer / boolean sparse CSR weights & lengths cast to float64
    int_csr = sp.csr_matrix(np.array([[0, 1], [1, 0]], dtype=np.int32))
    bool_csr = sp.csr_matrix(np.array([[False, True], [True, False]], dtype=bool))
    assert mh.to_csr_matrix(int_csr).dtype == np.float64
    assert mh.to_csr_matrix(bool_csr).dtype == np.float64

    # 3. IntraProjection non-mutation across two subnetworks with different models
    intra_comp = MosaicIntraProjection()
    intra_comp.source_cvar.value = "S"
    intra_comp.target_cvar.value = "S"
    intra_comp.weights.value = [[0.0, 0.2], [0.2, 0.0]]
    intra_comp.execute(None)
    shared_proj = intra_comp.intraProjection.value

    sn1 = MosaicSubnetwork()
    sn1.name.value = "rww1"
    sn1.model.value = ReducedWongWang()
    sn1.nnodes.value = 2
    sn1.projections.value = [shared_proj]
    sn1.execute(None)

    sn2 = MosaicSubnetwork()
    sn2.name.value = "rww2"
    sn2.model.value = ReducedWongWang()
    sn2.nnodes.value = 2
    sn2.projections.value = [shared_proj]
    sn2.execute(None)
    assert getattr(shared_proj, "_pending_source_cvar", None) == "S"
    assert sn1.subnetwork.value.projections[0] is not sn2.subnetwork.value.projections[0]

    # 4. backend='auto' falls back to python when C++ backend is unavailable
    conn = _make_small_connectivity(2)
    sn1.node_indices.value = [0, 1]
    sn1.projections.value = None
    sn1.execute(None)
    ns_single = MosaicNetworkSet()
    ns_single.subnets.value = [sn1.subnetwork.value]
    ns_single.connectivity.value = conn
    ns_single.execute(None)

    monkeypatch.setattr(msim_mod, "_cpp_backend_available", lambda: False)
    sim_auto_py = MosaicSimulator()
    sim_auto_py.network_set.value = ns_single.network_set.value
    sim_auto_py.simulation_length.value = 1.0
    sim_auto_py.backend.value = "auto"
    sim_auto_py.rng_mode.value = "auto"
    sim_auto_py.execute(None)
    assert sim_auto_py.simulator.value.backend == "python"
    assert sim_auto_py.simulator.value.rng_mode == "numpy"

    # 5. Multi-subnet schema parity across retain_traces=True/False + feature_params + eff_fs with mon_period
    sn_a = MosaicSubnetwork()
    sn_a.name.value = "a"
    sn_a.model.value = ReducedWongWang()
    sn_a.nnodes.value = 2
    sn_a.node_indices.value = [0, 1]
    sn_a.execute(None)

    sn_b = MosaicSubnetwork()
    sn_b.name.value = "b"
    sn_b.model.value = ReducedWongWang()
    sn_b.nnodes.value = 2
    sn_b.node_indices.value = [2, 3]
    sn_b.execute(None)

    conn4 = _make_small_connectivity(4)
    ns_multi = MosaicNetworkSet()
    ns_multi.subnets.value = [sn_a.subnetwork.value, sn_b.subnetwork.value]
    ns_multi.connectivity.value = conn4
    ns_multi.execute(None)

    for ret_flag in (True, False):
        sw_m = MosaicSweep()
        sw_m.network_set.value = ns_multi.network_set.value
        sw_m.sweeps.value = {"a.a": [0.25, 0.30]}
        sw_m.nstep.value = 20
        sw_m.features.value = ["mean", "std"]
        sw_m.feature_params.value = {"burn_in_ms": 0.5}
        sw_m.retain_traces.value = ret_flag
        sw_m.workers.value = 1
        sw_m.execute(None)
        assert set(sw_m.features_table.value.keys()) == {"a", "b"}
        assert "mean" in sw_m.features_table.value["a"]
        assert sw_m.features_table.value["a"]["mean"].shape == (2, 2)

    # Single-subnet retain_traces=False with feature_params + callable feature verifying mon_period eff_fs
    seen_fs = []

    def _capture_fs_feat(ts, fs=1.0, **kw):
        seen_fs.append(float(fs))
        return np.mean(ts, axis=0)

    import tvb.simulator.backend.cpp.notebook as cpp_nb

    monkeypatch.setattr(cpp_nb, "sweep", lambda *a, **k: (_ for _ in ()).throw(ImportError("no cpp")))
    sw_py_fs = MosaicSweep()
    sw_py_fs.network_set.value = ns_single.network_set.value
    sw_py_fs.sweeps.value = {"rww1.a": [0.25, 0.30]}
    sw_py_fs.nstep.value = 20
    sw_py_fs.monitor.value = "tavg"
    sw_py_fs.monitor_period.value = 5  # dt=0.1 -> sample period 0.5ms -> fs=2000Hz
    sw_py_fs.features.value = [_capture_fs_feat]
    sw_py_fs.retain_traces.value = False
    sw_py_fs.execute(None)
    assert len(seen_fs) > 0 and np.allclose(seen_fs[0], 2000.0)

    # Short Bold monitor (sim_len < bold_period) does not crash Python fallback or MosaicSweep
    sw_short_bold = MosaicSweep()
    sw_short_bold.network_set.value = ns_single.network_set.value
    sw_short_bold.sweeps.value = {"rww1.a": [0.25, 0.30]}
    sw_short_bold.nstep.value = 10
    sw_short_bold.monitor.value = "bold"
    sw_short_bold.bold_period.value = 2000.0
    sw_short_bold.features.value = ["mean"]
    sw_short_bold.execute(None)
    assert sw_short_bold.features_table.value is None


def test_mosaic_audit_regressions(monkeypatch):
    import tvb.simulator.backend.cpp.notebook as cpp_nb

    # 1. MosaicIntraProjection default & numeric cvar coercion + sparray weights/lengths + invalid cvar rejection
    intra_default = MosaicIntraProjection()
    intra_default.execute(None)
    assert np.array_equal(intra_default.intraProjection.value.source_cvar, np.array([0]))
    assert np.array_equal(intra_default.intraProjection.value.target_cvar, np.array([0]))

    for cvar_val in (0, [0], "0", "[0]"):
        ic = MosaicIntraProjection()
        ic.source_cvar.value = cvar_val
        ic.target_cvar.value = cvar_val
        ic.weights.value = sp.csr_array([[0, 1], [1, 0]], dtype=np.int32)
        ic.lengths.value = sp.coo_array([[0.0, 2.0], [2.0, 0.0]])
        ic.cv.value = 4.0
        ic.dt.value = 0.1
        ic.execute(None)
        p = ic.intraProjection.value
        assert sp.isspmatrix_csr(p.weights) and p.weights.dtype == np.float64
        assert sp.isspmatrix_csr(p.lengths) and p.lengths.dtype == np.float64
        assert np.array_equal(p.source_cvar, np.array([0]))
        assert np.array_equal(p.target_cvar, np.array([0]))

    for bad_cvar, exc_type in ((True, TypeError), ([False], TypeError), (0.5, ValueError), ([0.5], ValueError)):
        ic_bad = MosaicIntraProjection()
        ic_bad.source_cvar.value = bad_cvar
        with pytest.raises(exc_type):
            ic_bad.execute(None)

    # 2. MosaicSubnetwork deep-copy isolation across shared model & HeunStochastic, plus bare tuple stimulus
    shared_model = ReducedWongWang()
    shared_scheme = HeunStochastic(dt=0.1, noise=Additive(nsig=np.array([1e-4])))
    pattern = _make_two_node_stimulus(2)

    sn_a = MosaicSubnetwork()
    sn_a.name.value = "sn_a"
    sn_a.model.value = shared_model
    sn_a.scheme.value = shared_scheme
    sn_a.nnodes.value = 2
    sn_a.stimuli.value = (pattern, 0, 2.0)
    sn_a.execute(None)

    sn_b = MosaicSubnetwork()
    sn_b.name.value = "sn_b"
    sn_b.model.value = shared_model
    sn_b.scheme.value = shared_scheme
    sn_b.nnodes.value = 3
    sn_b.execute(None)

    assert sn_a.subnetwork.value.model is not shared_model
    assert sn_a.subnetwork.value.model is not sn_b.subnetwork.value.model
    assert sn_a.subnetwork.value.scheme is not shared_scheme
    assert sn_a.subnetwork.value.scheme is not sn_b.subnetwork.value.scheme
    assert sn_a.subnetwork.value.scheme.noise is not sn_b.subnetwork.value.scheme.noise
    assert len(sn_a.subnetwork.value.stimuli) == 1
    assert sn_a.subnetwork.value.stimuli[0].projection_scale == pytest.approx(2.0)

    # 3. parse_array_literal supports linspace / arange and blocks huge allocations
    np.testing.assert_allclose(parse_array_literal("np.linspace(0.0, 1.0, 5)"), np.linspace(0.0, 1.0, 5))
    np.testing.assert_array_equal(parse_array_literal("np.arange(4)"), np.arange(4))
    with pytest.raises(ValueError, match="exceeds limit"):
        parse_array_literal("np.arange(10_000_000)")
    with pytest.raises(ValueError, match="exceeds limit"):
        parse_array_literal("np.linspace(0.0, 1.0, 2_000_000)")

    # 4. MosaicSweep bare-string features="mean" and retain_traces=True vs False parity with burn_in_ms
    conn = _make_small_connectivity(2)
    sn_p = MosaicSubnetwork()
    sn_p.name.value = "ctx"
    sn_p.model.value = ReducedWongWang()
    sn_p.nnodes.value = 2
    sn_p.node_indices.value = [0, 1]
    sn_p.execute(None)
    ns_p = MosaicNetworkSet()
    ns_p.subnets.value = [sn_p.subnetwork.value]
    ns_p.connectivity.value = conn
    ns_p.execute(None)

    tables = {}
    for ret_flag in (True, False):
        sw = MosaicSweep()
        sw.network_set.value = ns_p.network_set.value
        sw.sweeps.value = {"ctx.a": [0.25, 0.30]}
        sw.nstep.value = 30
        sw.features.value = "mean"
        sw.feature_params.value = {"burn_in_ms": 1.0}
        sw.retain_traces.value = ret_flag
        sw.workers.value = 1
        sw.execute(None)
        tables[ret_flag] = sw.features_table.value["mean"]
    np.testing.assert_allclose(tables[True], tables[False], rtol=1e-12, atol=1e-12)

    # 5. Python fallback: single-subnet sparse node_indices=[2, 4] and shared_noise=True seed determinism
    conn6 = _make_small_connectivity(6)
    sn_sp = MosaicSubnetwork()
    sn_sp.name.value = "sparse_ctx"
    sn_sp.model.value = ReducedWongWang()
    sn_sp.scheme.value = HeunStochastic(dt=0.1, noise=Additive(nsig=np.array([5e-3])))
    sn_sp.nnodes.value = 2
    sn_sp.node_indices.value = [2, 4]
    sn_sp.execute(None)
    ns_sp = MosaicNetworkSet()
    ns_sp.subnets.value = [sn_sp.subnetwork.value]
    ns_sp.connectivity.value = conn6
    ns_sp.execute(None)

    monkeypatch.setattr(cpp_nb, "sweep", lambda *a, **k: (_ for _ in ()).throw(ImportError("mock no cpp")))

    sw_shared1 = MosaicSweep()
    sw_shared1.network_set.value = ns_sp.network_set.value
    sw_shared1.sweeps.value = {"sparse_ctx.a": [0.25, 0.25]}
    sw_shared1.nstep.value = 12
    sw_shared1.features.value = "mean"
    sw_shared1.seed.value = 77
    sw_shared1.shared_noise.value = True
    sw_shared1.retain_traces.value = True
    sw_shared1.execute(None)

    tavg_sp = sw_shared1.sweep_result.value.tavg["sparse_ctx"]
    assert tavg_sp.ndim == 5 and tavg_sp.shape[0] == 2 and tavg_sp.shape[1] >= 12 and tavg_sp.shape[2:] == (1, 2, 1)
    assert sw_shared1.features_table.value["mean"].shape == (2, 2)
    np.testing.assert_allclose(tavg_sp[0], tavg_sp[1], rtol=0.0, atol=0.0)

    sw_shared2 = MosaicSweep()
    sw_shared2.network_set.value = ns_sp.network_set.value
    sw_shared2.sweeps.value = {"sparse_ctx.a": [0.25, 0.25]}
    sw_shared2.nstep.value = 12
    sw_shared2.features.value = "mean"
    sw_shared2.seed.value = 99
    sw_shared2.shared_noise.value = True
    sw_shared2.retain_traces.value = True
    sw_shared2.execute(None)
    assert not np.allclose(tavg_sp[0], sw_shared2.sweep_result.value.tavg["sparse_ctx"][0])


def test_mosaic_hardening_helpers_and_projections():
    from xai_components.xai_tvb_mosaic import _helpers as mh

    # 1. Optional helpers consistently treat None, "", "None", "'None'" as None
    for blank in (None, "", "   ", "None", "'None'", '"None"'):
        assert mh.to_csr_matrix(blank) is None
        assert mh.parse_mode_map(blank) is None
        assert mh.parse_1d_float_array(blank) is None

    # 2. 1D sparse array rejected in to_csr_matrix
    if hasattr(sp, "csr_array"):
        arr_1d = sp.csr_array(np.array([1.0, 2.0]))
        if arr_1d.ndim == 1:
            with pytest.raises(ValueError, match="2D"):
                mh.to_csr_matrix(arr_1d)

    # 3. np.bool_ rejected in parse_cvar_spec
    with pytest.raises(TypeError, match="boolean"):
        mh.parse_cvar_spec(np.bool_(True))
    with pytest.raises(TypeError, match="boolean"):
        mh.parse_cvar_spec([np.bool_(False)])

    # 4. mode_map rejects boolean dtype and empty 2D arrays
    with pytest.raises(TypeError, match="boolean"):
        mh.parse_mode_map([[True]])
    with pytest.raises(ValueError, match="empty"):
        mh.parse_mode_map([[]])
    with pytest.raises(ValueError, match="empty"):
        mh.parse_mode_map(np.zeros((0, 2)))

    # 5. parse_1d_float_array rejects bool, 2D, empty, and non-finite inputs
    with pytest.raises(TypeError, match="boolean"):
        mh.parse_1d_float_array([True, False])
    with pytest.raises(ValueError, match="1D"):
        mh.parse_1d_float_array([[1.0, 2.0]])
    with pytest.raises(ValueError, match="empty"):
        mh.parse_1d_float_array([])
    with pytest.raises(ValueError, match="finite"):
        mh.parse_1d_float_array([1.0, np.nan])
    with pytest.raises(ValueError, match="finite"):
        mh.parse_1d_float_array([np.inf])

    # 6. Shared cfun isolation + scale/cv/dt validation on intra & inter projections
    shared_cfun = ClassicLinear(a=np.array([0.4]))
    intra1 = MosaicIntraProjection()
    intra1.weights.value = [[0.0, 0.2], [0.2, 0.0]]
    intra1.cfun.value = shared_cfun
    intra1.execute(None)

    intra2 = MosaicIntraProjection()
    intra2.weights.value = [[0.0, 0.3], [0.3, 0.0]]
    intra2.cfun.value = shared_cfun
    intra2.execute(None)
    assert intra1.intraProjection.value.cfun is not shared_cfun
    assert intra1.intraProjection.value.cfun is not intra2.intraProjection.value.cfun

    for bad_scale in (np.nan, np.inf, -np.inf):
        bad_intra = MosaicIntraProjection()
        bad_intra.scale.value = bad_scale
        with pytest.raises(ValueError, match="finite"):
            bad_intra.execute(None)

    for attr_name, bad_val in (("cv", 0.0), ("cv", -1.0), ("dt", 0.0), ("dt", -0.1)):
        bad_intra = MosaicIntraProjection()
        getattr(bad_intra, attr_name).value = bad_val
        with pytest.raises(ValueError, match="positive"):
            bad_intra.execute(None)

    src = MosaicSubnetwork()
    src.name.value = "s0"
    src.model.value = ReducedWongWang()
    src.execute(None)

    tgt = MosaicSubnetwork()
    tgt.name.value = "t0"
    tgt.model.value = ReducedWongWang()
    tgt.execute(None)

    inter1 = MosaicInterProjection()
    inter1.source.value = src.subnetwork.value
    inter1.target.value = tgt.subnetwork.value
    inter1.weights.value = [[0.1]]
    inter1.cfun.value = shared_cfun
    inter1.execute(None)

    inter2 = MosaicInterProjection()
    inter2.source.value = src.subnetwork.value
    inter2.target.value = tgt.subnetwork.value
    inter2.weights.value = [[0.2]]
    inter2.cfun.value = shared_cfun
    inter2.execute(None)
    assert inter1.interProjection.value.cfun is not shared_cfun
    assert inter1.interProjection.value.cfun is not inter2.interProjection.value.cfun

    bad_inter = MosaicInterProjection()
    bad_inter.source.value = src.subnetwork.value
    bad_inter.target.value = tgt.subnetwork.value
    bad_inter.cv.value = 0.0
    with pytest.raises(ValueError, match="positive"):
        bad_inter.execute(None)


def test_mosaic_subnetwork_and_network_set_hardening():
    # 1. Auto-infer nnodes from node_indices, and default to 1 when both omitted
    sn_auto = MosaicSubnetwork()
    sn_auto.name.value = "auto_n"
    sn_auto.model.value = ReducedWongWang()
    sn_auto.node_indices.value = [0, 2, 4]
    sn_auto.execute(None)
    assert sn_auto.subnetwork.value.nnodes == 3

    sn_blank_idx = MosaicSubnetwork()
    sn_blank_idx.name.value = "blank_idx"
    sn_blank_idx.model.value = ReducedWongWang()
    sn_blank_idx.node_indices.value = "None"
    sn_blank_idx.execute(None)
    assert sn_blank_idx.subnetwork.value.nnodes == 1

    # 2. Mismatch between nnodes and node_indices raises ValueError
    sn_mismatch = MosaicSubnetwork()
    sn_mismatch.model.value = ReducedWongWang()
    sn_mismatch.nnodes.value = 2
    sn_mismatch.node_indices.value = [0, 1, 2]
    with pytest.raises(ValueError, match="does not match"):
        sn_mismatch.execute(None)

    # 3. Invalid node_indices (bool, non-integer float, 2D) rejected
    for bad_idx, exc_cls in (([True, False], TypeError), ([0.5, 1.5], ValueError), ([[0, 1]], ValueError)):
        sn_bad = MosaicSubnetwork()
        sn_bad.model.value = ReducedWongWang()
        sn_bad.node_indices.value = bad_idx
        with pytest.raises(exc_cls):
            sn_bad.execute(None)

    # 4. Upstream stimulus pattern not mutated and Stim.target re-targeted cleanly
    pattern = _make_two_node_stimulus(2)
    orig_stim = Stim(stimulus=pattern, target=sn_blank_idx.subnetwork.value, target_cvar=np.array([0]))
    sn_stim = MosaicSubnetwork()
    sn_stim.name.value = "with_stim"
    sn_stim.model.value = ReducedWongWang()
    sn_stim.nnodes.value = 2
    sn_stim.stimuli.value = [orig_stim, pattern]
    sn_stim.execute(None)
    assert orig_stim.target is sn_blank_idx.subnetwork.value
    assert sn_stim.subnetwork.value.stimuli[0].target is sn_stim.subnetwork.value
    assert sn_stim.subnetwork.value.stimuli[1].stimulus is not pattern

    # 5. MosaicNetworkSet manual validation & upstream non-mutation
    ns_dict_err = MosaicNetworkSet()
    ns_dict_err.subnets.value = {"name": "bad_dict", "model": ReducedWongWang()}
    with pytest.raises(TypeError, match="Subnetwork"):
        ns_dict_err.execute(None)

    sn_a = MosaicSubnetwork()
    sn_a.name.value = "a"
    sn_a.model.value = ReducedWongWang()
    sn_a.node_indices.value = [0, 1]
    sn_a.execute(None)

    sn_b = MosaicSubnetwork()
    sn_b.name.value = "b"
    sn_b.model.value = ReducedWongWang()
    sn_b.node_indices.value = [2, 3]
    sn_b.execute(None)

    for bad_projs in ({"a": 1}, "invalid"):
        ns_bad_p = MosaicNetworkSet()
        ns_bad_p.subnets.value = [sn_a.subnetwork.value]
        ns_bad_p.projections.value = bad_projs
        with pytest.raises(TypeError, match="projections"):
            ns_bad_p.execute(None)

    inter = MosaicInterProjection()
    inter.source.value = sn_a.subnetwork.value
    inter.target.value = sn_b.subnetwork.value
    inter.weights.value = [[0.1, 0.0], [0.0, 0.1]]
    inter.mode_map.value = [[1]]
    inter.execute(None)

    ns_man = MosaicNetworkSet()
    ns_man.subnets.value = [sn_a.subnetwork.value, sn_b.subnetwork.value]
    ns_man.projections.value = [inter.interProjection.value]
    ns_man.conduction_speed.value = 5.0  # triggers warning without connectivity
    ns_man.execute(None)
    assert ns_man.network_set.value.subnets[0] is not sn_a.subnetwork.value
    assert ns_man.network_set.value.projections[0].source is ns_man.network_set.value.subnets[0]
    assert ns_man.network_set.value.projections[0].target is ns_man.network_set.value.subnets[1]

    conn4 = _make_small_connectivity(4)
    ns_conn = MosaicNetworkSet()
    ns_conn.subnets.value = [sn_a.subnetwork.value, sn_b.subnetwork.value]
    ns_conn.connectivity.value = conn4
    ns_conn.execute(None)
    assert ns_conn.network_set.value.subnets[0] is not sn_a.subnetwork.value


def test_mosaic_simulator_and_sweep_hardening(monkeypatch):
    import tvb.simulator.backend.cpp.notebook as cpp_nb

    conn = _make_small_connectivity(2)
    sn_comp = MosaicSubnetwork()
    sn_comp.name.value = "ctx"
    sn_comp.model.value = ReducedWongWang()
    sn_comp.scheme.value = HeunStochastic(dt=0.1, noise=Additive(nsig=np.array([1e-4])))
    sn_comp.node_indices.value = [0, 1]
    sn_comp.execute(None)

    ns_comp = MosaicNetworkSet()
    ns_comp.subnets.value = [sn_comp.subnetwork.value]
    ns_comp.connectivity.value = conn
    ns_comp.execute(None)
    net = ns_comp.network_set.value

    # 1. MosaicSimulator validates simulation_length, handles ProgressLogger/None, and isolates repeated runs
    sim_bad = MosaicSimulator()
    sim_bad.network_set.value = net
    sim_bad.simulation_length.value = 0.0
    with pytest.raises(ValueError, match="simulation_length"):
        sim_bad.execute(None)

    shared_mon = TemporalAverage(period=1.0)
    sim_prog = MosaicSimulator()
    sim_prog.network_set.value = net
    sim_prog.monitors.value = [ProgressLogger(period=1.0), shared_mon]
    sim_prog.simulation_length.value = 2.0
    sim_prog.backend.value = "python"
    sim_prog.execute(None)
    assert len(sim_prog.time_series_list.value) == 1
    assert sim_prog.simulator.value.nets is not net
    assert all(m is not shared_mon for m in sim_prog.simulator.value.monitors)

    # Repeated execution on the same net succeeds cleanly
    sim_prog.execute(None)
    assert len(sim_prog.time_series_list.value) == 1

    # 2. MosaicSweep kwarg collision rejected with ValueError
    for bad_key in ("grid", "nstep", "seed", "net"):
        sw_col = MosaicSweep()
        sw_col.network_set.value = net
        sw_col.sweeps.value = {bad_key: [0.1, 0.2]}
        with pytest.raises(ValueError, match="reserved"):
            sw_col.execute(None)

    # 3. Validation on simulation_length, monitor_period, bold_period, feature_params
    sw_bad_len = MosaicSweep()
    sw_bad_len.network_set.value = net
    sw_bad_len.sweeps.value = {"ctx.a": [0.25]}
    sw_bad_len.simulation_length.value = -5.0
    with pytest.raises(ValueError, match="simulation_length"):
        sw_bad_len.execute(None)

    sw_bad_mp = MosaicSweep()
    sw_bad_mp.network_set.value = net
    sw_bad_mp.sweeps.value = {"ctx.a": [0.25]}
    sw_bad_mp.monitor_period.value = 0
    with pytest.raises(ValueError, match="monitor_period"):
        sw_bad_mp.execute(None)

    sw_bad_bp = MosaicSweep()
    sw_bad_bp.network_set.value = net
    sw_bad_bp.sweeps.value = {"ctx.a": [0.25]}
    sw_bad_bp.bold_period.value = 0.0
    with pytest.raises(ValueError, match="bold_period"):
        sw_bad_bp.execute(None)

    sw_bad_fp = MosaicSweep()
    sw_bad_fp.network_set.value = net
    sw_bad_fp.sweeps.value = {"ctx.a": [0.25]}
    sw_bad_fp.feature_params.value = [1, 2]
    with pytest.raises(TypeError, match="feature_params"):
        sw_bad_fp.execute(None)

    # 4. Python fallback: 0D scalar sweep raises ValueError (not TypeError), single callable computed once,
    #    negative/large seeds work, and feature_params="None" accepted.
    monkeypatch.setattr(cpp_nb, "sweep", lambda *a, **k: (_ for _ in ()).throw(ImportError("mock no cpp")))

    sw_0d = MosaicSweep()
    sw_0d.network_set.value = net
    sw_0d.sweeps.value = {"ctx.a": 0.25}
    sw_0d.nstep.value = 5
    with pytest.raises(ValueError, match="1-D"):
        sw_0d.execute(None)

    call_count = 0

    def _single_callable_feat(ts, fs=1.0, **kw):
        nonlocal call_count
        call_count += 1
        return np.mean(ts, axis=0)

    sw_call = MosaicSweep()
    sw_call.network_set.value = net
    sw_call.sweeps.value = {"ctx.a": [0.25, 0.30]}
    sw_call.nstep.value = 10
    sw_call.features.value = _single_callable_feat
    sw_call.feature_params.value = "None"
    sw_call.retain_traces.value = True
    sw_call.seed.value = -123
    sw_call.execute(None)
    assert call_count == 2  # Once per sweep point, NOT computed twice
    assert isinstance(sw_call.features_table.value, dict) and len(sw_call.features_table.value) == 1
    assert next(iter(sw_call.features_table.value.values())).shape == (2, 2)

    # Large seed > 2**32 works cleanly
    sw_big_seed = MosaicSweep()
    sw_big_seed.network_set.value = net
    sw_big_seed.sweeps.value = {"ctx.a": [0.25, 0.30]}
    sw_big_seed.nstep.value = 5
    sw_big_seed.seed.value = 2**40 + 7
    sw_big_seed.execute(None)
    assert sw_big_seed.sweep_values.value.shape == (2, 1)

    # retain_traces=False with indices raises ValueError instead of silently dropping indices
    sw_idx_err = MosaicSweep()
    sw_idx_err.network_set.value = net
    sw_idx_err.sweeps.value = {"ctx.a": [0.25, 0.30]}
    sw_idx_err.nstep.value = 10
    sw_idx_err.features.value = ["mean"]
    sw_idx_err.feature_params.value = {"indices": [0]}
    sw_idx_err.retain_traces.value = False
    with pytest.raises(ValueError, match="indices"):
        sw_idx_err.execute(None)
