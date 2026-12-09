# -*- coding: utf-8 -*-
#
# "TheVirtualBrain - Widgets" package
#
# (c) 2022-2026, TVB Widgets Team
#

import copy
import math
from typing import Union

import numpy
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.time_series import TimeSeries, TimeSeriesRegion
from tvb.simulator.backend.mosaic_common import SweepResult
from tvb.simulator.monitors import Bold, Monitor, ProgressLogger, Raw, SubSample, TemporalAverage
from tvb.simulator.mosaic import NetworkSet
from tvb.simulator.mosaic import Simulator as TVBMosaicSimulator

from xai_components.base import Component, InArg, InCompArg, OutArg, xai_component
from xai_components.logger.builder import get_logger
from xai_components.utils import print_component_summary

from ._helpers import is_none_like, maybe_parse_literal

LOGGER = get_logger(__name__)


def _cpp_backend_available():
    try:
        from tvb.simulator.backend.cpp import CppBackend  # noqa: F401
        return True
    except ImportError:
        return False


def _build_python_sweep_monitor(monitor_kind, monitor_period, bold_period, min_dt):
    kind = str(monitor_kind or "tavg").strip().lower()
    eff_period = max(1, int(monitor_period))
    if kind in ("tavg", "none", "features"):
        return TemporalAverage(period=float(eff_period) * float(min_dt))
    if kind == "raw":
        return Raw()
    if kind == "subsample":
        return SubSample(period=float(eff_period) * float(min_dt))
    if kind == "bold":
        bp = 2000.0 if bold_period is None else float(bold_period)
        return Bold(period=bp)
    raise ValueError(
        f"Unsupported sweep monitor {monitor_kind!r}; expected 'tavg', 'raw', 'subsample', 'bold', 'features', or 'none'."
    )


def _reseed_subnet_noise(net_obj, base_seed, sweep_idx):
    for sn_idx, sn in enumerate(getattr(net_obj, "subnets", None) or ()):
        scheme = getattr(sn, "scheme", None)
        noise = getattr(scheme, "noise", None)
        if noise is not None and hasattr(noise, "random_stream"):
            noise.random_stream = numpy.random.RandomState(
                (int(base_seed) + int(sweep_idx) * 7919 + sn_idx) & 0xFFFFFFFF
            )


def _compute_eff_fs(fp_kw, times_ref, mon_kind, bold_period, min_dt, mon_period):
    """Determine effective sampling frequency (Hz), guarding against non-positive dt."""
    if "fs" in fp_kw:
        return float(fp_kw.pop("fs"))
    if times_ref is not None and len(times_ref) >= 2:
        dt_med = float(numpy.median(numpy.diff(times_ref)))
        if math.isfinite(dt_med) and dt_med > 0.0:
            return 1000.0 / dt_med
    if mon_kind == "bold":
        return 1000.0 / float(bold_period if bold_period is not None else 2000.0)
    if mon_kind == "raw":
        return 1000.0 / float(min_dt)
    return 1000.0 / (float(max(1, int(mon_period))) * float(min_dt))


def _run_python_sweep_fallback(
    net,
    sweeps_dict,
    eff_nstep,
    *,
    grid=False,
    monitor="tavg",
    monitor_period=1,
    bold_period=None,
    features=None,
    feature_params=None,
    retain_traces=True,
    seed=42,
    shared_noise=False,
):
    from tvb.inference.npe import _apply_mosaic_overrides

    params = {
        str(k): numpy.asarray(maybe_parse_literal(v), dtype=numpy.float32)
        for k, v in sweeps_dict.items()
    }
    for name, values in params.items():
        if values.ndim != 1 or values.size == 0:
            kind = "grid" if grid else "sweep"
            raise ValueError(f"{kind} parameter {name!r} must be a nonempty 1-D array")
    if grid:
        params = dict(
            zip(
                params,
                (a.ravel() for a in numpy.meshgrid(*params.values(), indexing="ij")),
            )
        )
    else:
        lengths = {len(v) for v in params.values()}
        if len(lengths) != 1:
            raise ValueError("All sweep parameter arrays must have the same length when grid=False.")

    param_keys = list(params.keys())
    cols = [params[k] for k in param_keys]
    sweep_values = (
        numpy.column_stack(cols).astype(numpy.float32)
        if len(cols) > 1
        else cols[0].reshape(-1, 1).astype(numpy.float32)
    )
    n_sweeps = int(sweep_values.shape[0])

    min_dt = min(float(sn.scheme.dt) for sn in net.subnets)
    sim_len = float(eff_nstep) * min_dt
    mon_kind = str(monitor or "tavg").strip().lower()
    want_traces = bool(retain_traces) and mon_kind not in ("none", "features")
    if features is None:
        feat_list = []
    elif isinstance(features, str):
        feat_list = [features]
    elif callable(features):
        feat_list = [features]
    else:
        feat_list = list(features)

    times_ref = None
    merged_rows = []
    has_empty_trace = False
    for i in range(n_sweeps):
        net_i = copy.deepcopy(net)
        _apply_mosaic_overrides(net_i, param_keys, sweep_values[i])
        if seed is not None:
            _reseed_subnet_noise(net_i, int(seed), 0 if shared_noise else i)
        if want_traces or feat_list or mon_kind == "bold":
            mon_i = _build_python_sweep_monitor(mon_kind, monitor_period, bold_period, min_dt)
            mons_i = [mon_i]
        else:
            mons_i = []
        sim_i = TVBMosaicSimulator(
            nets=net_i,
            monitors=mons_i,
            simulation_length=sim_len,
            backend="python",
            rng_mode="numpy",
        )
        sim_i.configure()
        row_seed = (
            ((int(seed) if shared_noise else int(seed) + i) & 0xFFFFFFFF)
            if seed is not None
            else None
        )
        out_i = sim_i.run(random_state=row_seed)
        if mons_i:
            t_i, d_i = out_i[0]
            t_arr = numpy.asarray(t_i, dtype=numpy.float64)
            d_arr = numpy.asarray(d_i, dtype=numpy.float64)
            if times_ref is None:
                times_ref = t_arr
            if d_arr.size == 0 or d_arr.ndim < 4:
                has_empty_trace = True
            else:
                merged_rows.append(d_arr)

    merged_arr = (
        numpy.stack(merged_rows, axis=0)
        if (merged_rows and not has_empty_trace)
        else None
    )
    tavg_dict = {}
    if merged_arr is not None:
        if net._is_merged_mode():
            for sn in net.subnets:
                idx = numpy.asarray(sn.node_indices, dtype=numpy.intp).ravel()
                tavg_dict[sn.name] = merged_arr[:, :, :, idx, :]
        elif len(net.subnets) == 1:
            tavg_dict[net.subnets[0].name] = merged_arr
        else:
            voi_off = 0
            node_off = 0
            for sn in net.subnets:
                nv = len(sn.model.variables_of_interest)
                nn = int(sn.nnodes)
                nm = int(getattr(sn.model, "number_of_modes", None) or merged_arr.shape[4])
                tavg_dict[sn.name] = merged_arr[
                    :, :, voi_off : voi_off + nv, node_off : node_off + nn, :nm
                ]
                voi_off += nv
                node_off += nn

    online_features = None
    if feat_list and tavg_dict:
        str_feats = [f for f in feat_list if isinstance(f, str)]
        call_feats = (
            [f for f in feat_list if not isinstance(f, str)]
            if not want_traces
            else []
        )
        if str_feats or call_feats:
            from tvb.simulator.backend.cpp import features as feat_mod

            fp_kw = dict(feature_params) if feature_params is not None else {}
            eff_fs = _compute_eff_fs(
                fp_kw, times_ref, mon_kind, bold_period, min_dt, monitor_period
            )
            online_features = {}
            for sname, sn_arr in tavg_dict.items():
                sn_feats = {}
                for fn in str_feats:
                    rows_f = []
                    for si in range(n_sweeps):
                        pairs = feat_mod.compute_features(
                            sn_arr[si],
                            [fn],
                            use_cpp=False,
                            fs=eff_fs,
                            times_ms=times_ref,
                            **fp_kw,
                        )
                        rows_f.append(numpy.asarray(pairs[0][1], dtype=numpy.float64))
                    sn_feats[fn] = numpy.stack(rows_f, axis=0)
                for fn in call_feats:
                    n_voi = int(sn_arr.shape[2])
                    rows_f = []
                    for si in range(n_sweeps):
                        voi_rows = []
                        for vi in range(n_voi):
                            ts_cur = (
                                sn_arr[si, :, vi, :, 0]
                                if sn_arr.shape[-1] == 1
                                else sn_arr[si, :, vi, :, :]
                            )
                            val = feat_mod.compute_feature(ts_cur, fn, fs=eff_fs, **fp_kw)
                            voi_rows.append(numpy.asarray(val, dtype=numpy.float64))
                        rows_f.append(numpy.stack(voi_rows, axis=0))
                    sn_feats[fn] = numpy.stack(rows_f, axis=0)
                online_features[sname] = sn_feats

    return SweepResult(
        tavg=(tavg_dict if want_traces else {}),
        merged_tavg=(merged_arr if want_traces else None),
        times=(times_ref if want_traces or has_empty_trace else None),
        sweep_values=sweep_values,
        backend="python",
        param_keys=param_keys,
        online_features=online_features,
    )


@xai_component(color='rgb(0, 153, 153)')
class MosaicSimulator(Component):
    """Configure and optionally run a Mosaic ``Simulator``, producing TVB ``TimeSeries`` outputs."""

    network_set: InCompArg[NetworkSet]
    monitors: InArg[Union[list, Monitor]]
    simulation_length: InArg[float]
    backend: InArg[str]
    rng_mode: InArg[str]
    connectivity: InArg[Connectivity]
    run_simulation: InArg[bool]

    simulator: OutArg[TVBMosaicSimulator]
    results: OutArg[list]
    time_series_list: OutArg[list]

    def __init__(self):
        super().__init__()
        self.done = False
        self.next = None
        self.simulation_length.value = 100.0
        self.backend.value = 'auto'
        self.rng_mode.value = 'auto'
        self.run_simulation.value = True

    def execute(self, ctx) -> None:
        net = self.network_set.value
        if net is None:
            raise ValueError("MosaicSimulator requires a 'network_set' input.")

        mons_raw = self.monitors.value
        if mons_raw is None:
            eff_monitors = [TemporalAverage(period=1.0)]
        elif isinstance(mons_raw, Monitor):
            eff_monitors = [mons_raw]
        else:
            eff_monitors = list(mons_raw)
            if not eff_monitors:
                eff_monitors = [TemporalAverage(period=1.0)]

        sim_len = (
            100.0 if self.simulation_length.value is None else float(self.simulation_length.value)
        )
        if not math.isfinite(sim_len) or sim_len <= 0.0:
            raise ValueError(
                f"MosaicSimulator 'simulation_length' must be positive and finite, got {sim_len}."
            )

        raw_backend = (
            "auto" if self.backend.value is None else str(self.backend.value).strip().lower()
        )
        if raw_backend == "auto":
            eff_backend = "cpp" if _cpp_backend_available() else "python"
        else:
            eff_backend = raw_backend

        raw_rng = (
            "auto" if self.rng_mode.value is None else str(self.rng_mode.value).strip().lower()
        )
        if raw_rng == "auto":
            eff_rng = "philox" if eff_backend == "cpp" else "numpy"
        else:
            eff_rng = raw_rng

        net_copy = copy.deepcopy(net)
        eff_monitors = [copy.deepcopy(m) for m in eff_monitors]

        sim = TVBMosaicSimulator(
            nets=net_copy,
            monitors=eff_monitors,
            simulation_length=sim_len,
            backend=eff_backend,
            rng_mode=eff_rng,
        )
        sim.configure()
        for mon in sim.monitors:
            if isinstance(mon, ProgressLogger):
                dt_val = float(getattr(mon, "dt", None) or getattr(sim, "_dt0", 0.1))
                if not hasattr(mon, "_dt"):
                    mon._dt = dt_val
                if not hasattr(mon, "_istep"):
                    mon._istep = max(1, int(round(float(mon.period) / dt_val)))
        self.simulator.value = sim
        print_component_summary(sim)

        should_run = True if self.run_simulation.value is None else bool(self.run_simulation.value)
        if not should_run:
            self.results.value = []
            self.time_series_list.value = []
            return

        raw_results = sim.run()
        self.results.value = raw_results

        conn = self.connectivity.value
        n_conn = None
        if conn is not None:
            if getattr(conn, "number_of_regions", None) in (None, 0) and hasattr(conn, "configure"):
                conn.configure()
            n_conn = int(
                getattr(conn, "number_of_regions", None) or conn.weights.shape[0]
            )

        ts_list = []
        for mon, item in zip(sim.monitors, raw_results):
            if item is None:
                continue
            times, data = item
            times_arr = numpy.asarray(times, dtype=numpy.float64)
            data_arr = numpy.asarray(data, dtype=numpy.float64)
            if data_arr.size == 0 or data_arr.ndim < 4:
                LOGGER.warning(
                    "Skipping TimeSeries construction for monitor %s: empty or <4D data with shape %s.",
                    type(mon).__name__,
                    data_arr.shape,
                )
                continue
            period = getattr(mon, "period", None)
            if period is None or float(period) <= 0.0:
                period = (
                    float(times_arr[1] - times_arr[0])
                    if times_arr.size >= 2
                    else float(getattr(sim, "_dt0", 1.0))
                )
            start_time = float(times_arr[0]) if times_arr.size > 0 else 0.0
            mon_name = type(mon).__name__
            matches_conn = (
                conn is not None
                and n_conn is not None
                and data_arr.ndim >= 3
                and int(data_arr.shape[2]) == n_conn
            )
            if matches_conn:
                ts = TimeSeriesRegion(
                    connectivity=conn,
                    data=data_arr,
                    time=times_arr,
                    sample_period=float(period),
                    start_time=start_time,
                    title=f"Regions {mon_name}",
                )
            else:
                ts = TimeSeries(
                    data=data_arr,
                    time=times_arr,
                    sample_period=float(period),
                    start_time=start_time,
                    title=mon_name,
                )
            ts.configure()
            print_component_summary(ts)
            ts_list.append(ts)

        self.time_series_list.value = ts_list


@xai_component(color='rgb(0, 153, 153)')
class MosaicSweep(Component):
    """Run paired or Cartesian-grid parameter sweeps over a Mosaic ``NetworkSet``."""

    network_set: InCompArg[NetworkSet]
    sweeps: InCompArg[dict]
    nstep: InArg[int]
    simulation_length: InArg[float]
    grid: InArg[bool]
    monitor: InArg[str]
    monitor_period: InArg[int]
    bold_period: InArg[float]
    features: InArg[Union[str, list]]
    feature_params: InArg[dict]
    retain_traces: InArg[bool]
    workers: InArg[int]
    seed: InArg[int]
    shared_noise: InArg[bool]

    sweep_result: OutArg[SweepResult]
    sweep_values: OutArg[numpy.ndarray]
    features_table: OutArg[dict]

    def __init__(self):
        super().__init__()
        self.done = False
        self.next = None
        self.nstep.value = 0
        self.simulation_length.value = 100.0
        self.grid.value = False
        self.monitor.value = 'tavg'
        self.monitor_period.value = 1
        self.retain_traces.value = True
        self.seed.value = 42
        self.shared_noise.value = False

    def execute(self, ctx) -> None:
        net = self.network_set.value
        if net is None or not getattr(net, "subnets", None):
            raise ValueError("MosaicSweep requires a configured 'network_set' with subnetworks.")

        sweeps_raw = maybe_parse_literal(self.sweeps.value)
        if not isinstance(sweeps_raw, dict) or not sweeps_raw:
            raise ValueError("MosaicSweep requires a non-empty 'sweeps' dictionary.")

        min_dt = min(float(sn.scheme.dt) for sn in net.subnets)
        if not math.isfinite(min_dt) or min_dt <= 0.0:
            raise ValueError(f"MosaicSweep requires positive finite subnetwork dt, got {min_dt}.")
        raw_nstep = 0 if self.nstep.value is None else int(self.nstep.value)
        if raw_nstep > 0:
            eff_nstep = raw_nstep
        else:
            sim_len = (
                100.0
                if self.simulation_length.value is None
                else float(self.simulation_length.value)
            )
            if not math.isfinite(sim_len) or sim_len <= 0.0:
                raise ValueError(
                    f"MosaicSweep 'simulation_length' must be positive and finite when nstep <= 0, got {sim_len}."
                )
            eff_nstep = max(1, int(math.ceil(sim_len / min_dt)))

        grid = bool(self.grid.value)
        mon = "tavg" if self.monitor.value is None else str(self.monitor.value)
        mon_period = 1 if self.monitor_period.value is None else int(self.monitor_period.value)
        if mon_period < 1:
            raise ValueError(f"MosaicSweep 'monitor_period' must be >= 1, got {mon_period}.")
        bold_period = (
            float(self.bold_period.value) if self.bold_period.value is not None else None
        )
        if bold_period is not None and (not math.isfinite(bold_period) or bold_period <= 0.0):
            raise ValueError(
                f"MosaicSweep 'bold_period' must be positive and finite, got {bold_period}."
            )
        raw_feats = self.features.value
        if isinstance(raw_feats, str):
            text = raw_feats.strip()
            if not text or text.strip("'\"") in ("", "None"):
                feat_list = None
            elif text.startswith(("[", "(")):
                parsed_feats = maybe_parse_literal(text)
                feat_list = (
                    [parsed_feats]
                    if isinstance(parsed_feats, str)
                    else (list(parsed_feats) if parsed_feats is not None else None)
                )
            else:
                feat_list = [text]
        elif callable(raw_feats):
            feat_list = [raw_feats]
        elif raw_feats is not None:
            feat_list = list(raw_feats)
        else:
            feat_list = None
        if feat_list is not None and len(feat_list) == 0:
            feat_list = None

        raw_feat_params = self.feature_params.value
        if is_none_like(raw_feat_params):
            feat_params = None
        else:
            feat_params = maybe_parse_literal(raw_feat_params)
            if feat_params is not None and not isinstance(feat_params, dict):
                raise TypeError(
                    f"MosaicSweep 'feature_params' must be a dict or None, got {type(feat_params).__name__}."
                )

        retain_traces = (
            True if self.retain_traces.value is None else bool(self.retain_traces.value)
        )
        workers = int(self.workers.value) if self.workers.value is not None else None
        seed = 42 if self.seed.value is None else int(self.seed.value)
        shared_noise = bool(self.shared_noise.value)

        sweeps_norm = {
            str(k): numpy.asarray(maybe_parse_literal(v)) for k, v in sweeps_raw.items()
        }

        if (
            feat_list
            and isinstance(feat_params, dict)
            and feat_params.get("indices")
            and (not retain_traces or str(mon).strip().lower() in ("none", "features"))
        ):
            raise ValueError(
                "MosaicSweep feature_params['indices'] requires retained traces (set retain_traces=True with a trace monitor)."
            )

        sweep_kwargs = {
            "grid": grid,
            "monitor": mon,
            "monitor_period": mon_period,
            "bold_period": bold_period,
            "features": feat_list,
            "feature_params": feat_params,
            "retain_traces": retain_traces,
            "workers": workers,
            "seed": seed,
            "shared_noise": shared_noise,
        }
        reserved_keys = set(sweep_kwargs) | {"net", "nstep"}
        colliding = sorted(k for k in sweeps_norm if k in reserved_keys)
        if colliding:
            raise ValueError(
                f"MosaicSweep 'sweeps' contains reserved parameter key(s): {', '.join(colliding)}."
            )

        try:
            from tvb.simulator.backend.cpp import notebook as nb

            res = nb.sweep(net, eff_nstep, **sweep_kwargs, **sweeps_norm)
        except ImportError as exc:
            LOGGER.warning(
                "C++ sweep backend unavailable (%s); falling back to Python sweep runner.",
                exc,
            )
            res = _run_python_sweep_fallback(
                net,
                sweeps_norm,
                eff_nstep,
                grid=grid,
                monitor=mon,
                monitor_period=mon_period,
                bold_period=bold_period,
                features=feat_list,
                feature_params=feat_params,
                retain_traces=retain_traces,
                seed=seed,
                shared_noise=shared_noise,
            )

        self.sweep_result.value = res
        self.sweep_values.value = numpy.asarray(res.sweep_values)

        if feat_list:
            kw = dict(feat_params) if feat_params is not None else {}
            mon_kind = str(mon).strip().lower()
            eff_fs = _compute_eff_fs(
                kw, getattr(res, "times", None), mon_kind, bold_period, min_dt, mon_period
            )

            has_traces = bool(getattr(res, "tavg", None)) or (getattr(res, "merged_tavg", None) is not None)
            has_online = bool(getattr(res, "online_features", None))

            all_online = False
            if has_online and not kw.get("indices"):
                if len(net.subnets) > 1:
                    all_online = all(
                        isinstance(res.online_features.get(sn.name), dict)
                        and all(f in res.online_features[sn.name] for f in feat_list)
                        for sn in net.subnets
                    )
                else:
                    sname0 = net.subnets[0].name
                    onl_map = (
                        res.online_features.get(sname0)
                        if sname0 in res.online_features
                        else (next(iter(res.online_features.values())) if len(res.online_features) == 1 else None)
                    )
                    all_online = isinstance(onl_map, dict) and all(f in onl_map for f in feat_list)

            if not has_traces and not has_online:
                LOGGER.warning("Sweep produced no traces or online features; setting features_table=None.")
                self.features_table.value = None
            else:
                if not has_traces:
                    if kw.get("indices"):
                        raise ValueError(
                            "MosaicSweep feature_params['indices'] requires retained traces (set retain_traces=True)."
                        )
                    if not all_online:
                        raise ValueError(
                            "MosaicSweep requested features that are unavailable in online_features without retained traces (set retain_traces=True)."
                        )
                    use_online = True
                else:
                    use_online = all_online and all(isinstance(f, str) for f in feat_list)

                if use_online:
                    # Online features already incorporated feature_params; avoid passing custom-ext keys
                    # which cause SweepResult.features(...) to bypass online_features and index empty traces.
                    online_kw = {k: kw[k] for k in ("svar", "order") if k in kw}
                    if len(net.subnets) > 1:
                        self.features_table.value = {
                            sn.name: res.features(feat_list, subnet=sn.name, fs=eff_fs, **online_kw)
                            for sn in net.subnets
                        }
                    else:
                        sname0 = net.subnets[0].name
                        self.features_table.value = res.features(
                            feat_list,
                            subnet=(sname0 if sname0 in res.online_features else None),
                            fs=eff_fs,
                            **online_kw,
                        )
                else:
                    offline_kw = dict(kw)
                    if getattr(res, "times", None) is not None and "times_ms" not in offline_kw:
                        offline_kw["times_ms"] = res.times
                    if len(net.subnets) > 1:
                        self.features_table.value = {
                            sn.name: res.features(feat_list, subnet=sn.name, fs=eff_fs, **offline_kw)
                            for sn in net.subnets
                        }
                    else:
                        sname0 = net.subnets[0].name
                        tavg_map = getattr(res, "tavg", None) or {}
                        self.features_table.value = res.features(
                            feat_list,
                            subnet=(sname0 if sname0 in tavg_map else None),
                            fs=eff_fs,
                            **offline_kw,
                        )
        else:
            self.features_table.value = None

        LOGGER.info(
            "MosaicSweep completed: backend=%s, n_sweeps=%d, nstep=%d, params=%s, features=%s",
            getattr(res, "backend", "unknown"),
            int(self.sweep_values.value.shape[0]) if self.sweep_values.value.ndim >= 1 else 0,
            eff_nstep,
            list(getattr(res, "param_keys", sweeps_norm.keys())),
            [f if isinstance(f, str) else getattr(f, "__name__", repr(f)) for f in feat_list]
            if feat_list
            else None,
        )
