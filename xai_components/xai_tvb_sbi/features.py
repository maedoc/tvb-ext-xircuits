# -*- coding: utf-8 -*-
#
# "TheVirtualBrain - Widgets" package
#
# (c) 2022-2026, TVB Widgets Team
#

from collections.abc import Mapping
from typing import Union

import numpy
from tvb.inference.features_pipeline import FeaturePipeline

from xai_components.base import Component, InArg, InCompArg, OutArg, xai_component

from ._common import maybe_parse_literal, parse_optional_array, parse_optional_str_or_list


def _has_feature(features_spec, target):
    if isinstance(features_spec, Mapping):
        return any(
            target in (vals if isinstance(vals, (list, tuple)) else [vals])
            for vals in features_spec.values()
        )
    if isinstance(features_spec, str):
        return features_spec == target
    return target in features_spec


def _extract_sc_tril(connectivity, spatial_reduction, roi_indices):
    raw_w = connectivity.weights if hasattr(connectivity, "weights") else connectivity
    w = numpy.asarray(maybe_parse_literal(raw_w), dtype=numpy.float64)
    if w.ndim != 2 or w.shape[0] != w.shape[1]:
        raise ValueError(
            f"connectivity weights must be a square 2D matrix to extract sc_tril, got shape {w.shape}."
        )
    sr_norm = str(spatial_reduction or "").strip().lower()
    if sr_norm in ("roi_subset", "roisubset", "spatialreduction.roisubset") and roi_indices:
        idx = [int(i) for i in roi_indices]
        w = w[numpy.ix_(idx, idx)]
    tril_i, tril_j = numpy.tril_indices(w.shape[0], k=-1)
    return w[tril_i, tril_j]


@xai_component(color='rgb(153, 51, 204)')
class FeaturePipelineConfig(Component):
    """Configure a TVB SBI ``FeaturePipeline`` with optional SC lower-triangle extraction."""

    features: InCompArg[Union[list, dict, str]]
    burn_in_ms: InArg[float]
    windows_ms: InArg[list]
    monitor_names: InArg[Union[str, list]]
    voi_indices: InArg[Union[list, dict]]
    peak_threshold: InArg[float]
    peak_min_distance_ms: InArg[float]
    connectivity: InArg[any]
    sc_tril: InArg[Union[list, numpy.ndarray]]
    fcd_win_samples: InArg[int]
    fcd_step_samples: InArg[int]
    stft_win_samples: InArg[int]
    stft_hop_samples: InArg[int]
    stft_f_max_hz: InArg[float]
    spatial_reduction: InArg[str]
    roi_indices: InArg[list]
    fs: InArg[float]
    nan_fill_value: InArg[float]
    feature_params: InArg[dict]

    feature_pipeline: OutArg[FeaturePipeline]

    def __init__(self):
        super().__init__()
        self.done = False
        self.next = None
        self.features.value = ['mean', 'std']
        self.burn_in_ms.value = 0.0
        self.peak_threshold.value = 0.0
        self.peak_min_distance_ms.value = 10.0
        self.fcd_win_samples.value = 10
        self.fcd_step_samples.value = 2
        self.stft_win_samples.value = 64
        self.stft_hop_samples.value = 32
        self.stft_f_max_hz.value = 60.0

    def execute(self, ctx) -> None:
        raw_features = self.features.value
        if raw_features is None:
            raise ValueError("FeaturePipelineConfig requires 'features'.")
        if isinstance(raw_features, str):
            text = raw_features.strip()
            if not text:
                raise ValueError("FeaturePipelineConfig 'features' string cannot be empty.")
            features = maybe_parse_literal(text) if text.startswith(("[", "(", "{")) else [text]
        else:
            features = raw_features
        if not features:
            raise ValueError("FeaturePipelineConfig 'features' must not be empty.")

        monitor_names = parse_optional_str_or_list(self.monitor_names.value)
        voi_indices = maybe_parse_literal(self.voi_indices.value)
        windows_ms = maybe_parse_literal(self.windows_ms.value)
        roi_indices = parse_optional_str_or_list(self.roi_indices.value)
        if isinstance(roi_indices, str):
            roi_indices = [int(roi_indices)]

        spatial_reduction = self.spatial_reduction.value
        sc_tril = parse_optional_array(self.sc_tril.value, dtype=numpy.float64)
        if sc_tril is not None:
            sc_tril = sc_tril.reshape(-1)
        elif _has_feature(features, "fc_sc_corr") and self.connectivity.value is not None:
            sc_tril = _extract_sc_tril(self.connectivity.value, spatial_reduction, roi_indices)

        feature_params = maybe_parse_literal(self.feature_params.value)
        fs_val = maybe_parse_literal(self.fs.value)

        pipeline = FeaturePipeline(
            features=features,
            feature_params=feature_params,
            monitor_names=monitor_names,
            voi_indices=voi_indices,
            burn_in_ms=0.0 if self.burn_in_ms.value is None else float(self.burn_in_ms.value),
            windows_ms=windows_ms,
            peak_threshold=(
                0.0 if self.peak_threshold.value is None else float(self.peak_threshold.value)
            ),
            peak_min_distance_ms=(
                10.0
                if self.peak_min_distance_ms.value is None
                else float(self.peak_min_distance_ms.value)
            ),
            sc_tril=sc_tril,
            fcd_win_samples=(
                10 if self.fcd_win_samples.value is None else int(self.fcd_win_samples.value)
            ),
            fcd_step_samples=(
                2 if self.fcd_step_samples.value is None else int(self.fcd_step_samples.value)
            ),
            stft_win_samples=(
                64 if self.stft_win_samples.value is None else int(self.stft_win_samples.value)
            ),
            stft_hop_samples=(
                32 if self.stft_hop_samples.value is None else int(self.stft_hop_samples.value)
            ),
            stft_f_max_hz=(
                60.0 if self.stft_f_max_hz.value is None else float(self.stft_f_max_hz.value)
            ),
            spatial_reduction=spatial_reduction,
            roi_indices=roi_indices,
            fs=fs_val,
            nan_fill_value=(
                float(self.nan_fill_value.value)
                if self.nan_fill_value.value is not None
                else None
            ),
        )
        self.feature_pipeline.value = pipeline
