# -*- coding: utf-8 -*-
#
# "TheVirtualBrain - Widgets" package
#
# (c) 2022-2026, TVB Widgets Team
#

from collections.abc import Iterable, Mapping
import os
from typing import Union

import numpy
from tvb.datatypes.inference import (
    AmortizedPosterior,
    PosteriorCalibrationReport,
    PosteriorResult,
    SimulationBank,
)
from tvb.datatypes.time_series import TimeSeries
from tvb.inference.calibration import evaluate_calibration
from tvb.inference.cde import _resolve_backend
from tvb.inference.features_pipeline import FeaturePipeline, _is_time_trace_pair
from tvb.inference.npe import (
    NPE,
    _normalize_estimator_kind,
    infer_posterior,
    resolve_attn_token_shape_kwargs,
    sample_prior_predictive,
    sbi_train_online,
)
from tvb.inference.priors import prior_from_dict
from tvb.simulator.monitors import Monitor

from xai_components.base import InArg, InCompArg, OutArg, xai_component
from xai_components.base_tvb import ComponentWithViewer
from xai_components.logger.builder import get_logger
from xai_components.utils import print_component_summary

from ._common import (
    parse_optional_array,
    parse_optional_bool,
    parse_optional_literal,
    parse_optional_str_or_list,
    resolve_sbi_output_dir,
    strip_literal_quotes,
)

LOGGER = get_logger(__name__)


def _normalize_backend(value):
    if value is None:
        return 'auto'
    if isinstance(value, str):
        cleaned = strip_literal_quotes(value)
        if cleaned in ("", "None"):
            return 'auto'
        return cleaned
    return str(value)


def _normalize_param_names(raw_names):
    parsed = parse_optional_str_or_list(raw_names)
    if parsed is None:
        return None
    if isinstance(parsed, str):
        return [parsed]
    return [str(n) for n in parsed]


def _normalize_monitors(raw_mons):
    if raw_mons is None:
        return None
    if isinstance(raw_mons, str):
        cleaned = strip_literal_quotes(raw_mons)
        if cleaned in ("", "None", "[]", "()"):
            return None
        raise ValueError(
            f"'monitors' must be a TVB Monitor or sequence of Monitor instances, got string {raw_mons!r}."
        )
    if isinstance(raw_mons, Monitor):
        return [raw_mons]
    if not isinstance(raw_mons, Iterable) or isinstance(raw_mons, (bytes, Mapping)):
        raise ValueError(
            f"'monitors' must be a TVB Monitor or sequence of Monitor instances, got {type(raw_mons).__name__}."
        )
    mons = list(raw_mons)
    if not mons:
        return None
    for i, mon in enumerate(mons):
        if not isinstance(mon, Monitor):
            raise ValueError(
                f"'monitors[{i}]' must be a TVB Monitor instance, got {type(mon).__name__}."
            )
    return mons


def _validate_attn_bias_array(attn_bias):
    bias_arr = parse_optional_array(attn_bias, dtype=numpy.float64)
    if bias_arr is None:
        return None
    if bias_arr.ndim != 2 or bias_arr.shape[0] == 0 or bias_arr.shape[0] != bias_arr.shape[1]:
        raise ValueError(
            f"'attn_bias' must be a non-empty square 2D array (T, T), got shape {bias_arr.shape}."
        )
    if not numpy.all(numpy.isfinite(bias_arr)):
        raise ValueError("'attn_bias' must contain only finite entries.")
    return bias_arr


def _extract_valid_bank_arrays(bank, label="SimulationBank"):
    """Validate and extract finite, mask-filtered ``(theta, features)`` arrays from a ``SimulationBank``."""
    if bank.theta is None or bank.features is None:
        raise ValueError(f"{label} requires both 'theta' and 'features'.")
    theta_arr = numpy.asarray(bank.theta, dtype=numpy.float64)
    feat_arr = numpy.asarray(bank.features, dtype=numpy.float64)
    if (
        theta_arr.ndim == 0
        or feat_arr.ndim == 0
        or theta_arr.shape[0] == 0
        or feat_arr.shape[0] == 0
        or theta_arr.size == 0
        or feat_arr.size == 0
    ):
        raise ValueError(f"{label} contains zero simulations or empty arrays.")
    if theta_arr.shape[0] != feat_arr.shape[0]:
        raise ValueError(
            f"{label} row count mismatch: theta has {theta_arr.shape[0]} rows, "
            f"features has {feat_arr.shape[0]}."
        )
    vm = getattr(bank, "valid_mask", None)
    if vm is not None:
        vm_arr = numpy.asarray(vm, dtype=bool).ravel()
        if vm_arr.size > 0:
            if vm_arr.size == theta_arr.shape[0]:
                theta_arr = theta_arr[vm_arr]
                feat_arr = feat_arr[vm_arr]
            elif not (
                getattr(bank, "n_sims", None) == vm_arr.size
                and int(vm_arr.sum()) == theta_arr.shape[0]
            ):
                raise ValueError(
                    f"{label} valid_mask length ({vm_arr.size}) does not match "
                    f"theta/features rows ({theta_arr.shape[0]})."
                )
    if theta_arr.shape[0] == 0:
        raise ValueError(f"{label} has zero valid simulations after valid_mask filtering.")
    if not (numpy.all(numpy.isfinite(theta_arr)) and numpy.all(numpy.isfinite(feat_arr))):
        raise ValueError(
            f"{label} contains non-finite theta/features after valid_mask filtering."
        )
    return theta_arr, feat_arr


def _validate_runtime_attn_bias(posterior, attn_bias, requested_backend):
    eff_backend_out = _normalize_backend(requested_backend)
    bias_arr = _validate_attn_bias_array(attn_bias)
    if bias_arr is None:
        return None, eff_backend_out
    est_kind = (
        posterior.estimator_kind
        if isinstance(posterior, AmortizedPosterior)
        else getattr(posterior, "estimator_kind", None)
    )
    if est_kind != "AttnMAF":
        raise ValueError(
            f"Runtime 'attn_bias' is only valid for AttnMAF posteriors, got {est_kind!r}."
        )
    req = eff_backend_out.strip().lower()
    post_backend = str(
        getattr(posterior, "backend_kind", getattr(posterior, "backend", "")) or ""
    ).strip().lower()
    if req == "auto":
        resolved_backend = (
            post_backend if post_backend in ("cpp", "numpy") else _resolve_backend("auto")
        )
    else:
        resolved_backend = _resolve_backend(req)
    if post_backend == "cpp" or resolved_backend == "cpp":
        raise ValueError(
            "Runtime 'attn_bias' overrides are not supported for C++ TVBN posteriors because "
            "C++ TVBN posteriors bake 'attn_bias' at fit time; omit runtime 'attn_bias' "
            "(leave attn_bias=None) to use the fitted bias, or train the posterior with "
            "backend='numpy' to override 'attn_bias' at inference/calibration time."
        )
    if req == "auto" and post_backend == "numpy":
        eff_backend_out = "numpy"
    return bias_arr, eff_backend_out


def _build_estimator_kwargs(
    estimator_kind,
    hidden_dims,
    n_transforms,
    n_components,
    n_bins,
    attn_bias,
    extra_kwargs,
):
    parsed_extra = parse_optional_literal(extra_kwargs)
    if parsed_extra is not None and not isinstance(parsed_extra, dict):
        raise ValueError(
            f"'estimator_kwargs' must be a dict, got {type(parsed_extra).__name__}."
        )
    est_kw = dict(parsed_extra or {})

    hdims = parse_optional_literal(hidden_dims)
    if hdims is not None and "hidden_dims" not in est_kw:
        if isinstance(hdims, (bool, numpy.bool_)):
            raise ValueError("'hidden_dims' must be an int or sequence of ints, not bool.")
        if isinstance(hdims, (int, numpy.integer)):
            est_kw["hidden_dims"] = [int(hdims)]
        else:
            hdim_list = list(hdims)
            if any(isinstance(h, (bool, numpy.bool_)) for h in hdim_list):
                raise ValueError("'hidden_dims' must contain ints, not bools.")
            est_kw["hidden_dims"] = [int(h) for h in hdim_list]

    n_tr = parse_optional_literal(n_transforms)
    if n_tr is not None and estimator_kind in ("MAF", "NSF", "AttnMAF"):
        if not any(k in est_kw for k in ("n_flows", "n_blocks", "flow_blocks")):
            est_kw["n_flows"] = int(n_tr)

    n_comp = parse_optional_literal(n_components)
    if n_comp is not None and estimator_kind == "MDN":
        est_kw.setdefault("n_components", int(n_comp))

    n_bins_val = parse_optional_literal(n_bins)
    if n_bins_val is not None and estimator_kind == "NSF":
        est_kw.setdefault("n_bins", int(n_bins_val))

    if "attn_bias" in est_kw:
        kw_bias = _validate_attn_bias_array(est_kw["attn_bias"])
        if kw_bias is None:
            est_kw.pop("attn_bias", None)
        else:
            if estimator_kind != "AttnMAF":
                raise ValueError(
                    f"'attn_bias' is only supported when estimator='AttnMAF', got {estimator_kind!r}."
                )
            est_kw["attn_bias"] = kw_bias

    bias_arr = _validate_attn_bias_array(attn_bias)
    if bias_arr is not None:
        if estimator_kind != "AttnMAF":
            raise ValueError(
                f"'attn_bias' is only supported when estimator='AttnMAF', got {estimator_kind!r}."
            )
        if "attn_bias" not in est_kw:
            est_kw["attn_bias"] = bias_arr

    return est_kw


def _resolve_prior_from_posterior(posterior, explicit_prior):
    if explicit_prior is not None:
        return explicit_prior
    if isinstance(posterior, AmortizedPosterior):
        if posterior.prior_spec:
            return prior_from_dict(posterior.prior_spec)
        return None
    return getattr(posterior, "prior", None)


def _resolve_pipeline_from_posterior(posterior, explicit_pipeline):
    if explicit_pipeline is not None:
        return explicit_pipeline
    if isinstance(posterior, AmortizedPosterior) and posterior.feature_config:
        if "features" in posterior.feature_config:
            return FeaturePipeline.from_dict(posterior.feature_config)
    return None


def _is_token_posterior(posterior):
    if isinstance(posterior, AmortizedPosterior):
        meta = posterior.training_metadata or {}
        return posterior.estimator_kind == "AttnMAF" or bool(meta.get("is_token_mode", False))
    return (
        getattr(posterior, "estimator_kind", None) == "AttnMAF"
        or bool(getattr(posterior, "is_token_mode", False))
    )


def _ts_title_aliases(ts, idx):
    aliases = [idx]
    title = getattr(ts, "title", None)
    if title:
        t_str = str(title).strip()
        if t_str:
            aliases.append(t_str)
            for prefix in ("Regions ", "Surface "):
                if t_str.startswith(prefix):
                    short = t_str[len(prefix):].strip()
                    if short:
                        aliases.append(short)
    return aliases


def _extract_observation_from_data(
    observed_data, feature_pipeline, obs_idx, is_token_mode, token_shape=None
):
    if isinstance(observed_data, SimulationBank):
        if observed_data.features is None:
            raise ValueError("SimulationBank has features=None; cannot extract observation.")
        feats_raw = observed_data.features
        if getattr(feats_raw, "ndim", None) is None:
            feats_raw = numpy.asarray(feats_raw)
        if feats_raw.ndim < 1 or feats_raw.shape[0] == 0:
            raise ValueError("SimulationBank features array is empty.")
        idx = int(obs_idx)
        if idx < 0 or idx >= feats_raw.shape[0]:
            raise IndexError(
                f"obs_idx={idx} out of range for SimulationBank with {feats_raw.shape[0]} rows."
            )
        vm = getattr(observed_data, "valid_mask", None)
        if vm is not None:
            vm_arr = numpy.asarray(vm, dtype=bool).ravel()
            if vm_arr.size == feats_raw.shape[0] and not vm_arr[idx]:
                raise ValueError(
                    f"SimulationBank row obs_idx={idx} is marked invalid in valid_mask."
                )
        return numpy.asarray(feats_raw[idx], dtype=numpy.float64)

    if isinstance(observed_data, TimeSeries):
        if feature_pipeline is None:
            raise ValueError(
                "InferPosterior requires 'feature_pipeline' (or posterior.feature_config) to featurize TimeSeries."
            )
        ts_data = numpy.asarray(observed_data.data, dtype=numpy.float64)
        ts_time = getattr(observed_data, "time", None)
        t_arr = (
            numpy.asarray(ts_time, dtype=numpy.float64).ravel()
            if ts_time is not None and numpy.asarray(ts_time).size > 0
            else None
        )
        fs_val = feature_pipeline.fs
        if fs_val is None and getattr(observed_data, "sample_period", None):
            fs_val = float(observed_data.sample_rate)

        trace_in = (t_arr, ts_data) if t_arr is not None else ts_data
        batch_first = False if (t_arr is None and ts_data.ndim == 3) else None
        feats = feature_pipeline.transform(trace_in, fs=fs_val, batch_first=batch_first)
        return numpy.asarray(feats[0], dtype=numpy.float64)

    if _is_time_trace_pair(observed_data):
        if feature_pipeline is None:
            raise ValueError(
                "InferPosterior requires 'feature_pipeline' (or posterior.feature_config) to featurize (time, data)."
            )
        t_arr = numpy.asarray(observed_data[0], dtype=numpy.float64).ravel()
        fs_val = feature_pipeline.fs
        if fs_val is None and t_arr.size >= 2:
            diffs = numpy.diff(t_arr)
            pos = diffs[diffs > 0.0]
            if pos.size > 0:
                fs_val = 1000.0 / float(numpy.median(pos))
        feats = feature_pipeline.transform(observed_data, fs=fs_val)
        return numpy.asarray(feats[0], dtype=numpy.float64)

    if isinstance(observed_data, (list, tuple)) and len(observed_data) > 0:
        if all(isinstance(el, TimeSeries) for el in observed_data):
            if feature_pipeline is None:
                raise ValueError(
                    "InferPosterior requires 'feature_pipeline' (or posterior.feature_config) to featurize TimeSeries."
                )
            is_multi_mon = (
                len(getattr(feature_pipeline, "_entries", ())) > 1
                or getattr(feature_pipeline, "monitor_names", None) is not None
            )
            if not is_multi_mon:
                if len(observed_data) == 1:
                    return _extract_observation_from_data(
                        observed_data[0],
                        feature_pipeline,
                        obs_idx,
                        is_token_mode,
                        token_shape=token_shape,
                    )
                idx = int(obs_idx)
                if idx < 0 or idx >= len(observed_data):
                    raise IndexError(
                        f"obs_idx={idx} out of range for {len(observed_data)} TimeSeries items."
                    )
                return _extract_observation_from_data(
                    observed_data[idx],
                    feature_pipeline,
                    0,
                    is_token_mode,
                    token_shape=token_shape,
                )
            trace_map = {}
            times_map = {}
            fs_map = {}
            for mi, ts in enumerate(observed_data):
                d_arr = numpy.asarray(ts.data, dtype=numpy.float64)
                if d_arr.ndim == 3:
                    d_arr = d_arr[:, :, :, None]
                elif d_arr.ndim == 2:
                    d_arr = d_arr[:, None, :, None]
                ts_time = getattr(ts, "time", None)
                t_arr = (
                    numpy.asarray(ts_time, dtype=numpy.float64).ravel()
                    if ts_time is not None and numpy.asarray(ts_time).size > 0
                    else None
                )
                ts_fs = float(ts.sample_rate) if getattr(ts, "sample_period", None) else None
                for key in _ts_title_aliases(ts, mi):
                    if isinstance(key, str) and key in trace_map:
                        continue
                    trace_map[key] = d_arr[None, ...]
                    if t_arr is not None:
                        times_map[key] = t_arr
                    if ts_fs is not None:
                        fs_map[key] = ts_fs
            if len(observed_data) == 1:
                trace_map[None] = trace_map[0]
                if 0 in times_map:
                    times_map[None] = times_map[0]
                if 0 in fs_map:
                    fs_map[None] = fs_map[0]
            eff_fs = feature_pipeline.fs if feature_pipeline.fs is not None else (fs_map or None)
            feats = feature_pipeline.transform(
                trace_map,
                fs=eff_fs,
                times_ms=(times_map if times_map else None),
            )
            return numpy.asarray(feats[0], dtype=numpy.float64)

        if all(_is_time_trace_pair(el) for el in observed_data):
            if feature_pipeline is None:
                raise ValueError(
                    "InferPosterior requires 'feature_pipeline' (or posterior.feature_config) to featurize trace tuples."
                )
            is_multi_mon = (
                len(getattr(feature_pipeline, "_entries", ())) > 1
                or getattr(feature_pipeline, "monitor_names", None) is not None
            )
            if is_multi_mon:
                trace_map = {}
                fs_map = {}
                for mi, pair in enumerate(observed_data):
                    trace_map[mi] = pair
                    if feature_pipeline.fs is None:
                        t_arr = numpy.asarray(pair[0], dtype=numpy.float64).ravel()
                        if t_arr.size >= 2:
                            diffs = numpy.diff(t_arr)
                            pos = diffs[diffs > 0.0]
                            if pos.size > 0:
                                fs_map[mi] = 1000.0 / float(numpy.median(pos))
                eff_fs = (
                    feature_pipeline.fs if feature_pipeline.fs is not None else (fs_map or None)
                )
                feats = feature_pipeline.transform(trace_map, fs=eff_fs)
                return numpy.asarray(feats[0], dtype=numpy.float64)
            idx = int(obs_idx)
            if idx < 0 or idx >= len(observed_data):
                raise IndexError(
                    f"obs_idx={idx} out of range for {len(observed_data)} trace tuples."
                )
            return _extract_observation_from_data(
                observed_data[idx],
                feature_pipeline,
                0,
                is_token_mode,
                token_shape=token_shape,
            )

    arr = parse_optional_array(observed_data, dtype=numpy.float64)
    if arr is None:
        raise ValueError("observed_data could not be parsed into a valid array.")
    if is_token_mode and arr.ndim == 3:
        treat_as_token_batch = (
            feature_pipeline is None
            or token_shape is None
            or arr.shape[1:] == tuple(token_shape)
        )
        if treat_as_token_batch:
            idx = int(obs_idx)
            if idx < 0 or idx >= arr.shape[0]:
                raise IndexError(
                    f"obs_idx={idx} out of range for token batch with {arr.shape[0]} rows."
                )
            return numpy.asarray(arr[idx], dtype=numpy.float64)
    if feature_pipeline is not None and (
        arr.ndim >= 3 or (arr.ndim == 2 and not is_token_mode)
    ):
        if arr.ndim == 5:
            idx = int(obs_idx)
            if idx < 0 or idx >= arr.shape[0]:
                raise IndexError(
                    f"obs_idx={idx} out of range for trace batch with {arr.shape[0]} rows."
                )
            feats = feature_pipeline.transform(arr[idx:idx + 1])
            return numpy.asarray(feats[0], dtype=numpy.float64)
        batch_first = False if arr.ndim == 3 else None
        feats = feature_pipeline.transform(arr, batch_first=batch_first)
        return numpy.asarray(feats[0], dtype=numpy.float64)
    return arr


@xai_component(color='rgb(153, 51, 204)')
class OnlineSimulationBank(ComponentWithViewer):
    """Run prior-predictive simulations via ``sample_prior_predictive`` to build a ``SimulationBank``."""

    simulator_or_net: InCompArg[any]
    prior: InCompArg[any]
    feature_pipeline: InArg[FeaturePipeline]
    param_names: InArg[list]
    n_sims: InArg[int]
    simulation_length: InArg[float]
    n_steps: InArg[int]
    monitors: InArg[list]
    chunk_size: InArg[int]
    seed: InArg[int]
    noise_seed: InArg[int]
    n_threads: InArg[int]
    discard_invalid: InArg[bool]
    state_abs_bound: InArg[float]
    backend: InArg[str]
    output_dir: InArg[str]

    simulation_bank: OutArg[SimulationBank]
    theta: OutArg[numpy.ndarray]
    features: OutArg[numpy.ndarray]

    def __init__(self):
        super().__init__()
        self.done = False
        self.next = None
        self.n_sims.value = 1000
        self.chunk_size.value = 0
        self.seed.value = 42
        self.noise_seed.value = 1337
        self.n_threads.value = 0
        self.discard_invalid.value = True
        self.state_abs_bound.value = 0.0
        self.backend.value = 'auto'

    def execute(self, ctx) -> None:
        sim_or_net = self.simulator_or_net.value
        prior = self.prior.value
        if sim_or_net is None:
            raise ValueError("OnlineSimulationBank requires 'simulator_or_net'.")
        if prior is None:
            raise ValueError("OnlineSimulationBank requires 'prior'.")

        n_steps_val = parse_optional_literal(self.n_steps.value)
        sim_len_val = parse_optional_literal(self.simulation_length.value)

        bank = sample_prior_predictive(
            simulator_or_net=sim_or_net,
            prior=prior,
            param_names=_normalize_param_names(self.param_names.value),
            feature_pipeline=self.feature_pipeline.value,
            n_sims=1000 if self.n_sims.value is None else int(self.n_sims.value),
            chunk_size=0 if self.chunk_size.value is None else int(self.chunk_size.value),
            seed=42 if self.seed.value is None else int(self.seed.value),
            noise_seed=1337 if self.noise_seed.value is None else int(self.noise_seed.value),
            n_threads=0 if self.n_threads.value is None else int(self.n_threads.value),
            discard_invalid=parse_optional_bool(self.discard_invalid.value, default=True),
            state_abs_bound=(
                0.0 if self.state_abs_bound.value is None else float(self.state_abs_bound.value)
            ),
            backend=_normalize_backend(self.backend.value),
            n_steps=int(n_steps_val) if n_steps_val is not None else None,
            simulation_length=float(sim_len_val) if sim_len_val is not None else None,
            monitors=_normalize_monitors(self.monitors.value),
        )

        self.simulation_bank.value = bank
        self.theta.value = numpy.asarray(bank.theta) if bank.theta is not None else None
        self.features.value = numpy.asarray(bank.features) if bank.features is not None else None

        out_dir = resolve_sbi_output_dir(self.output_dir.value, ctx)
        if out_dir is not None:
            bank.save(os.path.join(out_dir, "simulation_bank.npz"))

        print_component_summary(bank)


@xai_component(color='rgb(153, 51, 204)')
class TrainPosteriorCDE(ComponentWithViewer):
    """Train an ``AmortizedPosterior`` (MDN/MAF/NSF/AttnMAF) from a ``SimulationBank`` or online."""

    prior: InCompArg[any]
    simulation_bank: InArg[SimulationBank]
    simulator_or_net: InArg[any]
    feature_pipeline: InArg[FeaturePipeline]
    param_names: InArg[list]
    estimator: InArg[str]
    ensemble_size: InArg[int]
    hidden_dims: InArg[list]
    n_transforms: InArg[int]
    n_components: InArg[int]
    n_bins: InArg[int]
    attn_bias: InArg[any]
    epochs: InArg[int]
    batch_size: InArg[int]
    lr: InArg[float]
    validation_fraction: InArg[float]
    patience: InArg[int]
    n_sims: InArg[int]
    simulation_length: InArg[float]
    monitors: InArg[list]
    chunk_size: InArg[int]
    seed: InArg[int]
    n_threads: InArg[int]
    return_bank: InArg[bool]
    backend: InArg[str]
    estimator_kwargs: InArg[dict]
    train_kwargs: InArg[dict]
    output_dir: InArg[str]

    posterior: OutArg[AmortizedPosterior]
    simulation_bank_out: OutArg[SimulationBank]

    def __init__(self):
        super().__init__()
        self.done = False
        self.next = None
        self.estimator.value = 'MAF'
        self.ensemble_size.value = 1
        self.epochs.value = 200
        self.batch_size.value = 256
        self.lr.value = 1e-3
        self.validation_fraction.value = 0.1
        self.patience.value = 10
        self.n_sims.value = 1000
        self.chunk_size.value = 0
        self.seed.value = 42
        self.n_threads.value = 0
        self.return_bank.value = True
        self.backend.value = 'auto'

    def execute(self, ctx) -> None:
        prior = self.prior.value
        if prior is None:
            raise ValueError("TrainPosteriorCDE requires 'prior'.")

        bank = self.simulation_bank.value
        sim_or_net = self.simulator_or_net.value
        if bank is not None and sim_or_net is not None:
            raise ValueError(
                "TrainPosteriorCDE requires either 'simulation_bank' or 'simulator_or_net', not both."
            )
        if bank is None and sim_or_net is None:
            raise ValueError(
                "TrainPosteriorCDE requires either 'simulation_bank' (Bank mode) or 'simulator_or_net' (Online mode)."
            )

        est_kind = _normalize_estimator_kind(self.estimator.value or 'MAF')
        ens_size = 1 if self.ensemble_size.value is None else int(self.ensemble_size.value)
        eff_backend = _normalize_backend(self.backend.value)
        seed = 42 if self.seed.value is None else int(self.seed.value)
        n_threads = 0 if self.n_threads.value is None else int(self.n_threads.value)

        est_kw = _build_estimator_kwargs(
            est_kind,
            self.hidden_dims.value,
            self.n_transforms.value,
            self.n_components.value,
            self.n_bins.value,
            self.attn_bias.value,
            self.estimator_kwargs.value,
        )

        parsed_tr_kw = parse_optional_literal(self.train_kwargs.value)
        if parsed_tr_kw is not None and not isinstance(parsed_tr_kw, dict):
            raise ValueError(
                f"'train_kwargs' must be a dict, got {type(parsed_tr_kw).__name__}."
            )
        tr_kw = dict(parsed_tr_kw or {})
        tr_kw.setdefault("n_epochs", 200 if self.epochs.value is None else int(self.epochs.value))
        tr_kw.setdefault(
            "batch_size", 256 if self.batch_size.value is None else int(self.batch_size.value)
        )
        tr_kw.setdefault("learning_rate", 1e-3 if self.lr.value is None else float(self.lr.value))
        tr_kw.setdefault(
            "validation_fraction",
            0.1 if self.validation_fraction.value is None else float(self.validation_fraction.value),
        )
        tr_kw.setdefault("patience", 10 if self.patience.value is None else int(self.patience.value))
        tr_kw.setdefault("seed", seed)
        tr_kw.setdefault("n_threads", n_threads)

        pnames = _normalize_param_names(self.param_names.value)

        if bank is not None:
            theta_arr, feat_arr = _extract_valid_bank_arrays(
                bank, label="TrainPosteriorCDE simulation_bank"
            )

            fcfg = dict(bank.feature_config or {})
            if self.feature_pipeline.value is not None and "features" not in fcfg:
                merged_fcfg = dict(self.feature_pipeline.value.to_dict())
                merged_fcfg.update(fcfg)
                fcfg = merged_fcfg
            resolve_attn_token_shape_kwargs(est_kind, fcfg, feat_arr, est_kw)

            npe = NPE(
                estimator=est_kind,
                ensemble_size=ens_size,
                estimator_kwargs=est_kw,
                backend=eff_backend,
            )
            npe.fit(prior, theta_arr, feat_arr, **tr_kw)
            eff_pnames = (
                pnames
                if pnames is not None
                else (list(bank.param_names) if bank.param_names else list(getattr(prior, "names", [])))
            )
            bank_seed = getattr(bank, "seed", None)
            n_sims_meta = (
                int(bank.n_sims) if getattr(bank, "n_sims", None) else int(len(bank.theta))
            )
            dt = npe.to_datatype(
                param_names=eff_pnames,
                feature_names=list(bank.feature_names or []),
                feature_config=fcfg,
                training_metadata={
                    "simulator_gid": bank.simulator_gid,
                    "n_sims": n_sims_meta,
                    "n_valid": int(theta_arr.shape[0]),
                    "seed": int(tr_kw["seed"]),
                    "bank_seed": int(bank_seed) if bank_seed is not None else None,
                    "bank_gid": str(getattr(bank, "gid", "") or ""),
                },
            )
            bank_out = bank
        else:
            want_bank = parse_optional_bool(self.return_bank.value, default=True)
            sim_len_val = parse_optional_literal(self.simulation_length.value)
            res = sbi_train_online(
                simulator_or_net=sim_or_net,
                prior=prior,
                param_names=pnames,
                feature_pipeline=self.feature_pipeline.value,
                n_sims=1000 if self.n_sims.value is None else int(self.n_sims.value),
                chunk_size=0 if self.chunk_size.value is None else int(self.chunk_size.value),
                estimator=est_kind,
                ensemble_size=ens_size,
                estimator_kwargs=est_kw,
                train_kwargs=tr_kw,
                seed=seed,
                n_threads=n_threads,
                backend=eff_backend,
                return_bank=want_bank,
                simulation_length=float(sim_len_val) if sim_len_val is not None else None,
                monitors=_normalize_monitors(self.monitors.value),
            )
            if want_bank:
                dt, bank_out = res
            else:
                dt, bank_out = res, None

        self.posterior.value = dt
        self.simulation_bank_out.value = bank_out

        out_dir = resolve_sbi_output_dir(self.output_dir.value, ctx)
        if out_dir is not None:
            dt.save(os.path.join(out_dir, "amortized_posterior.npz"))

        print_component_summary(dt)


@xai_component(color='rgb(153, 51, 204)')
class CalibratePosterior(ComponentWithViewer):
    """Evaluate Simulation-Based Calibration, coverage, shrinkage, and KS uniformity."""

    posterior: InCompArg[any]
    calibration_bank: InArg[SimulationBank]
    simulator_or_net: InArg[any]
    prior: InArg[any]
    feature_pipeline: InArg[FeaturePipeline]
    param_names: InArg[list]
    theta_cal: InArg[Union[list, numpy.ndarray]]
    x_cal: InArg[Union[list, numpy.ndarray]]
    n_calibration: InArg[int]
    n_posterior_samples: InArg[int]
    levels: InArg[list]
    simulation_length: InArg[float]
    monitors: InArg[list]
    seed: InArg[int]
    n_threads: InArg[int]
    attn_bias: InArg[any]
    backend: InArg[str]
    output_dir: InArg[str]

    calibration_report: OutArg[PosteriorCalibrationReport]

    def __init__(self):
        super().__init__()
        self.done = False
        self.next = None
        self.n_calibration.value = 100
        self.n_posterior_samples.value = 200
        self.levels.value = [0.5, 0.9]
        self.seed.value = 10042
        self.n_threads.value = 0
        self.backend.value = 'auto'

    def execute(self, ctx) -> None:
        posterior = self.posterior.value
        if posterior is None:
            raise ValueError("CalibratePosterior requires 'posterior'.")

        eff_backend = _normalize_backend(self.backend.value)
        seed = 10042 if self.seed.value is None else int(self.seed.value)
        n_threads = 0 if self.n_threads.value is None else int(self.n_threads.value)
        n_post_samp = (
            200 if self.n_posterior_samples.value is None else int(self.n_posterior_samples.value)
        )
        levels_raw = parse_optional_literal(self.levels.value)
        if levels_raw is None:
            levels = [0.5, 0.9]
        else:
            if not isinstance(levels_raw, (list, tuple, numpy.ndarray)):
                raise ValueError(
                    "CalibratePosterior 'levels' must be a list, tuple, or ndarray of floats in (0, 1), "
                    f"got {type(levels_raw).__name__}."
                )
            if isinstance(levels_raw, numpy.ndarray) and levels_raw.ndim == 0:
                raise ValueError(
                    "CalibratePosterior 'levels' must be a 1D sequence of floats in (0, 1), not a scalar."
                )
            level_items = list(levels_raw)
            if not level_items:
                raise ValueError("CalibratePosterior 'levels' must not be empty.")
            if any(isinstance(lv, (bool, numpy.bool_)) for lv in level_items):
                raise ValueError(
                    "CalibratePosterior 'levels' must contain numeric values in (0, 1), not booleans."
                )
            levels = [float(lv) for lv in level_items]
            if not all(numpy.isfinite(lv) and 0.0 < lv < 1.0 for lv in levels):
                raise ValueError(
                    f"CalibratePosterior 'levels' entries must all be finite floats in (0, 1), got {levels}."
                )
        attn_bias, eff_backend = _validate_runtime_attn_bias(
            posterior, self.attn_bias.value, eff_backend
        )

        eff_prior = _resolve_prior_from_posterior(posterior, self.prior.value)

        cal_bank = self.calibration_bank.value
        theta_in = parse_optional_array(self.theta_cal.value, dtype=numpy.float64)
        x_in = parse_optional_array(self.x_cal.value, dtype=numpy.float64)

        train_meta = (
            getattr(posterior, "training_metadata", None)
            if isinstance(posterior, AmortizedPosterior)
            else None
        ) or {}
        eff_train_sim_seed = (
            train_meta.get("bank_seed")
            if train_meta.get("bank_seed") is not None
            else train_meta.get("seed")
        )
        train_bank_gid = str(train_meta.get("bank_gid") or "")

        if cal_bank is not None:
            cal_bank_gid = str(getattr(cal_bank, "gid", "") or "")
            if train_bank_gid and cal_bank_gid and cal_bank_gid == train_bank_gid:
                LOGGER.warning(
                    "CalibratePosterior calibration_bank has the same gid=%s as the training simulation bank; "
                    "calibration should use independent held-out simulations.",
                    cal_bank_gid,
                )
            if (
                eff_train_sim_seed is not None
                and getattr(cal_bank, "seed", None) is not None
                and int(cal_bank.seed) == int(eff_train_sim_seed)
            ):
                LOGGER.warning(
                    "CalibratePosterior calibration_bank has seed=%s matching training simulation seed; "
                    "calibration should use independent held-out simulations.",
                    cal_bank.seed,
                )
            theta_cal, x_cal = _extract_valid_bank_arrays(
                cal_bank, label="CalibratePosterior calibration_bank"
            )
            if eff_prior is None and getattr(cal_bank, "prior_spec", None):
                eff_prior = prior_from_dict(cal_bank.prior_spec)
        elif theta_in is not None or x_in is not None:
            if theta_in is None or x_in is None:
                raise ValueError(
                    "CalibratePosterior requires both 'theta_cal' and 'x_cal' when providing explicit calibration arrays."
                )
            if (
                theta_in.ndim == 0
                or x_in.ndim == 0
                or theta_in.shape[0] == 0
                or x_in.shape[0] == 0
                or theta_in.size == 0
                or x_in.size == 0
            ):
                raise ValueError(
                    "CalibratePosterior 'theta_cal' and 'x_cal' must be non-empty arrays."
                )
            if theta_in.shape[0] != x_in.shape[0]:
                raise ValueError(
                    f"CalibratePosterior row count mismatch: theta_cal has {theta_in.shape[0]} rows, "
                    f"x_cal has {x_in.shape[0]}."
                )
            if not (numpy.all(numpy.isfinite(theta_in)) and numpy.all(numpy.isfinite(x_in))):
                raise ValueError(
                    "CalibratePosterior 'theta_cal' and 'x_cal' must contain only finite entries."
                )
            theta_cal = theta_in
            x_cal = x_in
        elif self.simulator_or_net.value is not None:
            if eff_prior is None:
                raise ValueError(
                    "CalibratePosterior requires 'prior' (or posterior with prior_spec) to generate calibration simulations."
                )
            if eff_train_sim_seed is not None and int(eff_train_sim_seed) == seed:
                LOGGER.warning(
                    "CalibratePosterior online seed=%s matches training simulation seed; "
                    "pass a distinct seed for held-out calibration.",
                    seed,
                )
            pnames = _normalize_param_names(self.param_names.value)
            if pnames is None and isinstance(posterior, AmortizedPosterior) and posterior.param_names:
                pnames = list(posterior.param_names)
            eff_fpipe = _resolve_pipeline_from_posterior(posterior, self.feature_pipeline.value)
            sim_backend = "auto" if eff_backend.strip().lower() == "numpy" else eff_backend
            cal_noise_seed = (seed + 1337) & 0x7FFFFFFF
            sim_len_val = parse_optional_literal(self.simulation_length.value)
            gen_bank = sample_prior_predictive(
                simulator_or_net=self.simulator_or_net.value,
                prior=eff_prior,
                param_names=pnames,
                feature_pipeline=eff_fpipe,
                n_sims=100 if self.n_calibration.value is None else int(self.n_calibration.value),
                seed=seed,
                noise_seed=cal_noise_seed,
                n_threads=n_threads,
                backend=sim_backend,
                simulation_length=float(sim_len_val) if sim_len_val is not None else None,
                monitors=_normalize_monitors(self.monitors.value),
            )
            theta_cal, x_cal = _extract_valid_bank_arrays(
                gen_bank, label="CalibratePosterior generated calibration bank"
            )
        else:
            raise ValueError(
                "CalibratePosterior requires 'calibration_bank', both ('theta_cal', 'x_cal'), or 'simulator_or_net'."
            )

        report = evaluate_calibration(
            posterior=posterior,
            prior=eff_prior,
            theta_cal=theta_cal,
            x_cal=x_cal,
            n_posterior_samples=n_post_samp,
            levels=levels,
            seed=seed,
            n_threads=n_threads,
            attn_bias=attn_bias,
            backend=eff_backend,
        )
        self.calibration_report.value = report

        out_dir = resolve_sbi_output_dir(self.output_dir.value, ctx)
        if out_dir is not None:
            report.save(os.path.join(out_dir, "calibration_report.npz"))

        print_component_summary(report)


@xai_component(color='rgb(153, 51, 204)')
class InferPosterior(ComponentWithViewer):
    """Draw posterior samples, MAP estimate, and active subspace for an observation."""

    posterior: InCompArg[any]
    x_obs: InArg[Union[list, numpy.ndarray]]
    observed_data: InArg[any]
    feature_pipeline: InArg[FeaturePipeline]
    obs_idx: InArg[int]
    n_samples: InArg[int]
    seed: InArg[int]
    compute_active_subspace: InArg[bool]
    attn_bias: InArg[any]
    true_theta: InArg[Union[list, numpy.ndarray]]
    backend: InArg[str]
    output_dir: InArg[str]

    posterior_result: OutArg[PosteriorResult]
    samples: OutArg[numpy.ndarray]
    map_estimate: OutArg[numpy.ndarray]

    def __init__(self):
        super().__init__()
        self.done = False
        self.next = None
        self.obs_idx.value = 0
        self.n_samples.value = 4000
        self.seed.value = 0
        self.compute_active_subspace.value = True
        self.backend.value = 'auto'

    def execute(self, ctx) -> None:
        posterior = self.posterior.value
        if posterior is None:
            raise ValueError("InferPosterior requires 'posterior'.")

        obs_idx = 0 if self.obs_idx.value is None else int(self.obs_idx.value)
        if obs_idx < 0:
            raise ValueError(f"obs_idx must be non-negative, got {obs_idx}.")
        is_tok = _is_token_posterior(posterior)

        token_shape = None
        if isinstance(posterior, AmortizedPosterior) and posterior.feature_config:
            ts_cfg = posterior.feature_config.get("token_shape")
            if isinstance(ts_cfg, (list, tuple)) and len(ts_cfg) == 2:
                token_shape = (int(ts_cfg[0]), int(ts_cfg[1]))
        elif getattr(posterior, "token_shape", None) is not None:
            ts_cfg = posterior.token_shape
            if isinstance(ts_cfg, (list, tuple)) and len(ts_cfg) == 2:
                token_shape = (int(ts_cfg[0]), int(ts_cfg[1]))

        x_obs_arr = parse_optional_array(self.x_obs.value, dtype=numpy.float64)
        if x_obs_arr is not None:
            if (not is_tok and x_obs_arr.ndim == 2) or (is_tok and x_obs_arr.ndim == 3):
                if obs_idx >= x_obs_arr.shape[0]:
                    raise IndexError(
                        f"obs_idx={obs_idx} out of range for x_obs with {x_obs_arr.shape[0]} rows."
                    )
                x_obs_arr = x_obs_arr[obs_idx]
        elif self.observed_data.value is not None:
            eff_fpipe = _resolve_pipeline_from_posterior(posterior, self.feature_pipeline.value)
            x_obs_arr = _extract_observation_from_data(
                self.observed_data.value,
                eff_fpipe,
                obs_idx,
                is_tok,
                token_shape=token_shape,
            )
        else:
            raise ValueError("InferPosterior requires either 'x_obs' or 'observed_data'.")

        x_obs_arr = numpy.asarray(x_obs_arr, dtype=numpy.float64)
        if x_obs_arr.size == 0:
            raise ValueError("InferPosterior observation 'x_obs' must not be empty.")
        if not numpy.all(numpy.isfinite(x_obs_arr)):
            raise ValueError("InferPosterior observation 'x_obs' must contain only finite entries.")

        tt_arr = parse_optional_array(self.true_theta.value, dtype=numpy.float64)
        tt_vec = None
        if tt_arr is not None and tt_arr.size > 0:
            if tt_arr.ndim == 2:
                if obs_idx >= tt_arr.shape[0]:
                    raise IndexError(
                        f"obs_idx={obs_idx} out of range for true_theta with {tt_arr.shape[0]} rows."
                    )
                tt_vec = tt_arr[obs_idx].reshape(-1)
            elif tt_arr.ndim <= 1:
                tt_vec = tt_arr.reshape(-1)
            else:
                raise ValueError(
                    f"InferPosterior 'true_theta' must be 1D or 2D, got shape {tt_arr.shape}."
                )
            if not numpy.all(numpy.isfinite(tt_vec)):
                raise ValueError("InferPosterior 'true_theta' must contain only finite entries.")

        eff_backend = _normalize_backend(self.backend.value)
        attn_bias, eff_backend = _validate_runtime_attn_bias(
            posterior, self.attn_bias.value, eff_backend
        )
        n_samples = 4000 if self.n_samples.value is None else int(self.n_samples.value)
        seed = 0 if self.seed.value is None else int(self.seed.value)
        comp_as = parse_optional_bool(self.compute_active_subspace.value, default=True)

        result = infer_posterior(
            posterior=posterior,
            x_obs=x_obs_arr,
            n_samples=n_samples,
            seed=seed,
            attn_bias=attn_bias,
            compute_active_subspace=comp_as,
            backend=eff_backend,
        )

        self.posterior_result.value = result
        self.samples.value = (
            numpy.asarray(result.samples, dtype=numpy.float64)
            if result.samples is not None
            else None
        )
        self.map_estimate.value = (
            numpy.asarray(result.map_estimate, dtype=numpy.float64)
            if result.map_estimate is not None
            else None
        )

        out_dir = resolve_sbi_output_dir(self.output_dir.value, ctx)
        if out_dir is not None:
            result.save(os.path.join(out_dir, "posterior_result.npz"))
            true_theta_path = os.path.join(out_dir, "true_theta.npy")
            if tt_vec is not None:
                numpy.save(true_theta_path, tt_vec)
            elif os.path.exists(true_theta_path):
                os.remove(true_theta_path)

        print_component_summary(result)
