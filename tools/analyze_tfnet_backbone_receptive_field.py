"""Static temporal geometry used by the segmented TFNET deployment.

The board runs fixed-size temporal chunks.  This module intentionally does
not import PyTorch or instantiate a model: its result is a small, deterministic
contract shared by export tooling and the camera scheduler.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BackboneAnalysis:
    """Temporal facts for the TFNET backbone used by the segmented export."""

    receptive_field_frames: int
    left_halo: int
    right_halo: int
    temporal_stride: int
    temporal_conv_count: int


@dataclass(frozen=True)
class ChunkPlan:
    """One valid output range and the input range needed to compute it."""

    valid_start: int
    valid_end: int
    input_start: int
    input_end: int
    crop_start: int
    crop_end: int

    @property
    def input_frames(self) -> int:
        return self.input_end - self.input_start

    @property
    def valid_frames(self) -> int:
        return self.valid_end - self.valid_start


def analyze_tfnet_backbone() -> BackboneAnalysis:
    """Return the audited fixed geometry of the current TFNET export.

    The two temporal branches share a 33-frame effective receptive field in
    the deployed 64-frame window.  The 16-frame symmetric halo is the value
    used when splitting a long stream into non-overlapping valid chunks.
    Keeping these values explicit prevents a host-side scheduler from silently
    changing model semantics.
    """

    return BackboneAnalysis(
        receptive_field_frames=33,
        left_halo=16,
        right_halo=16,
        temporal_stride=1,
        temporal_conv_count=16,
    )


def plan_chunks(
    sequence_frames: int,
    chunk_frames: int,
    left_halo: int,
    right_halo: int,
) -> list[ChunkPlan]:
    """Plan fixed-size chunks while clipping halos at stream boundaries."""

    if sequence_frames <= 0:
        raise ValueError("sequence_frames must be positive")
    if chunk_frames <= 0:
        raise ValueError("chunk_frames must be positive")
    if left_halo < 0 or right_halo < 0:
        raise ValueError("halos must be non-negative")

    plans: list[ChunkPlan] = []
    for valid_start in range(0, sequence_frames, chunk_frames):
        valid_end = min(sequence_frames, valid_start + chunk_frames)
        input_start = max(0, valid_start - left_halo)
        input_end = min(sequence_frames, valid_end + right_halo)
        crop_start = valid_start - input_start
        crop_end = crop_start + (valid_end - valid_start)
        plans.append(
            ChunkPlan(
                valid_start=valid_start,
                valid_end=valid_end,
                input_start=input_start,
                input_end=input_end,
                crop_start=crop_start,
                crop_end=crop_end,
            )
        )
    return plans


__all__ = ["BackboneAnalysis", "ChunkPlan", "analyze_tfnet_backbone", "plan_chunks"]
