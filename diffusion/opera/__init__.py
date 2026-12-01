"""OPERA - minimal reference implementation of the method (Era3D backbone).

Not a benchmark-reproduction package: there is no evaluation, scoring, statistics, dataset
orchestration or job scheduling here. See README.md.
"""
from .config import CONFIGS, GuidanceConfig, TrainConfig, ACTIVE_VIEWS, DEPTH_VIEWS
from .features import AggregationNetwork, FeatureExtractor, GuidanceFeatureExtractor, select_views
from .heads import GlobalMappingHead, SpatialMappingHead
from .losses import (cka_loss, cosine_loss, l2_std_per_channel, l2_std_whole_map,
                     spatial_alignment_loss)
from .guidance import GPAMBundle, guidance_step, norm_grad, sample_with_guidance

__all__ = [
    "CONFIGS", "GuidanceConfig", "TrainConfig", "ACTIVE_VIEWS", "DEPTH_VIEWS",
    "AggregationNetwork", "FeatureExtractor", "GuidanceFeatureExtractor", "select_views",
    "SpatialMappingHead", "GlobalMappingHead",
    "l2_std_per_channel", "l2_std_whole_map", "cka_loss", "cosine_loss", "spatial_alignment_loss",
    "GPAMBundle", "guidance_step", "norm_grad", "sample_with_guidance",
]
