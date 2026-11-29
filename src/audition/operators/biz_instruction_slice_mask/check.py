# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""BIZ-INSTRUCTION-SLICE-MASK: instruction segments excluded from sampling.

Reads the per-segment instructions of an episode and masks the frames of the
segments whose instruction marks idle or no-operation time.
"""

from collections.abc import Mapping
from typing import Any

import numpy as np

from audition import protocols
from audition import reporting
from audition import status
from audition.mathutils import runs

DEFAULT_CAPTION_KEY = "sub_instructions"
DEFAULT_INSTRUCTION_FILE = "instructions.json"

_SLICE_FIELDS = ("instruction", "start_frame", "end_frame")


class InstructionSliceMaskCheck(protocols.Operator):
    """Masks the frames of instruction segments that should not be sampled.

    The instruction file is a JSON object whose `caption_key` entry lists
    segments, each with an `instruction` text and a closed frame range
    `start_frame` to `end_frame`. Segments whose instruction, after
    stripping whitespace, equals one of `masked_instructions` are written to
    a ``sampling_exclusion`` mask on the frame axis of `reference_signal`.
    Frame ranges are clipped to that axis.

    Verdict:
        pass: The segments are well formed, whether or not any is masked.
            The mask never takes part in gating.
        fail: A parameter is invalid, the reference signal or the
            instruction file is missing or empty, or a segment is malformed.

    Plan parameters (see `params_spec`):
        reference_signal: Signal key whose length defines the frame axis;
            required.
        masked_instructions: Instruction texts to exclude; required.
        caption_key: Key of the segment list inside the instruction file.
        instruction_file: Name of the instruction JSON file.
    """

    operator_id = "BIZ-INSTRUCTION-SLICE-MASK"
    variant_id = "mbdf"
    version = "0.1.0"
    supported_formats = ("mbdf",)
    scope = "episode"
    stage = "post_convert"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return {
            "type": "object",
            "properties": {
                "reference_signal": {"type": "string"},
                "masked_instructions": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "caption_key": {
                    "type": "string",
                    "default": DEFAULT_CAPTION_KEY,
                },
                "instruction_file": {
                    "type": "string",
                    "default": DEFAULT_INSTRUCTION_FILE,
                },
            },
            "required": ["reference_signal", "masked_instructions"],
            "additionalProperties": False,
        }

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Builds the sampling-exclusion mask from the instruction segments.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A passing report with one mask over the state frame axis.

        Raises:
            status.DataDefectError: If a parameter is invalid, the reference
                signal or the instruction file is missing or empty, or a
                segment is malformed.
        """
        view = ctx.view
        if view is None:
            raise status.DataDefectError(
                "missing EpisodeView",
                reason_code=status.MISSING_REQUIRED_ASSET,
                suggestion="make sure an MbdfView is generated and provided",
            )

        reference_signal = self.params.get("reference_signal")
        if not reference_signal or not isinstance(reference_signal, str):
            raise status.DataDefectError(
                f"reference_signal must be a non-empty string: "
                f"{reference_signal}",
                reason_code=status.DATA_DEFECT,
                suggestion="configure the reference_signal parameter",
            )
        masked_instructions = _parse_masked_instructions(
            self.params.get("masked_instructions")
        )
        caption_key = str(self.params.get("caption_key", DEFAULT_CAPTION_KEY))
        instruction_file = str(
            self.params.get("instruction_file", DEFAULT_INSTRUCTION_FILE)
        )

        n_steps = _reference_length(view, reference_signal)
        slices = _load_slices(view, instruction_file, caption_key)

        masked_texts = set(masked_instructions)
        segment_invalid = np.zeros(n_steps, dtype=bool)
        masked_slices: list[dict[str, Any]] = []
        max_end_frame = -1

        for index, item in enumerate(slices):
            instruction, start_frame, end_frame = _parse_slice(
                item, index, caption_key
            )
            max_end_frame = max(max_end_frame, end_frame)
            if instruction not in masked_texts:
                continue

            start = max(0, start_frame)
            end = min(n_steps - 1, end_frame)
            if end >= start:
                segment_invalid[start : end + 1] = True

            masked_slices.append(
                {
                    "index": index,
                    "instruction": instruction,
                    "start_frame": start_frame,
                    "end_frame": end_frame,
                    "n_frames": max(0, end - start + 1),
                }
            )

        n_invalid = int(segment_invalid.sum())
        details = {
            "caption_key": caption_key,
            "instruction_file": instruction_file,
            "masked_instructions": list(masked_instructions),
            "reference_signal": reference_signal,
            "n_steps": n_steps,
            "n_slices": len(slices),
            "n_masked_slices": len(masked_slices),
            "n_invalid": n_invalid,
            "ratio": n_invalid / n_steps,
            "max_end_frame": max_end_frame,
            "masked_slices": masked_slices,
        }

        mask = reporting.MaskEvidence(
            mask_id=f"BIZ-INSTRUCTION-SLICE-MASK:{reference_signal}",
            asset_id=reference_signal,
            domain="state_frame",
            timeline_id="state",
            time_base="frame_index",
            length=n_steps,
            usage="sampling_exclusion",
            denominator_ref=reporting.full_axis_denominator("state"),
            rle=runs.bool_to_rle(segment_invalid),
            participates_in_gate=False,
        )

        summary = (
            f"excluded {len(masked_slices)} masked instruction slices "
            f"({n_invalid} frames)"
            if masked_slices
            else "no masked instruction slices detected"
        )

        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=summary,
            details=details,
            masks=[mask],
            observed={
                "n_slices": len(slices),
                "n_masked_slices": len(masked_slices),
                "n_invalid_frames": n_invalid,
                "ratio": n_invalid / n_steps,
            },
        )


def _parse_masked_instructions(raw_masked: Any) -> tuple[str, ...]:
    """Returns the stripped instruction texts that are to be masked.

    Args:
        raw_masked: The `masked_instructions` parameter.

    Returns:
        The instruction texts without surrounding whitespace.

    Raises:
        status.DataDefectError: If the parameter is not a non-empty list or
            contains a blank text.
    """
    if not raw_masked or not isinstance(raw_masked, (list, tuple)):
        raise status.DataDefectError(
            f"masked_instructions must be a non-empty list: {raw_masked}",
            reason_code=status.DATA_DEFECT,
            suggestion="configure at least one instruction text to mask out",
        )
    masked_instructions = tuple(str(text).strip() for text in raw_masked)
    if not all(masked_instructions):
        raise status.DataDefectError(
            "instruction texts in masked_instructions must not be empty",
            reason_code=status.DATA_DEFECT,
            suggestion=(
                "make sure masked_instructions elements are non-empty strings"
            ),
        )
    return masked_instructions


def _reference_length(
    view: protocols.EpisodeView, reference_signal: str
) -> int:
    """Returns the number of frames of the reference signal.

    Args:
        view: Episode view.
        reference_signal: Signal key whose length defines the frame axis.

    Returns:
        The positive number of frames.

    Raises:
        status.DataDefectError: If the signal is absent
            (``MISSING_REQUIRED_ASSET``) or has no frames (``DATA_DEFECT``).
    """
    signals = view.list_signals()
    if reference_signal not in signals:
        raise status.DataDefectError(
            f"reference signal missing: reference_signal={reference_signal}",
            reason_code=status.MISSING_REQUIRED_ASSET,
            observed={
                "reference_signal": reference_signal,
                "available_signals": signals,
            },
            suggestion=f"check the reference signal config or add signal "
            f"{reference_signal}",
        )

    tensor = view.load_signal(reference_signal)
    values = np.asarray(
        tensor.cpu().numpy() if hasattr(tensor, "cpu") else tensor
    )
    n_steps = int(values.shape[0])
    if n_steps <= 0:
        raise status.DataDefectError(
            f"reference signal {reference_signal} must have > 0 sampled frames",
            reason_code=status.DATA_DEFECT,
            suggestion="make sure the reference signal has frames",
        )
    return n_steps


def _load_slices(
    view: protocols.EpisodeView, instruction_file: str, caption_key: str
) -> list[Any]:
    """Loads the segment list from the instruction file.

    Args:
        view: Episode view.
        instruction_file: Name of the instruction JSON file.
        caption_key: Key of the segment list inside the file.

    Returns:
        The non-empty list of segments; the items are not validated.

    Raises:
        status.DataDefectError: If the file or the key is missing
            (``MISSING_REQUIRED_ASSET``), or the file is not a JSON object
            or the entry is not a non-empty list (``DATA_DEFECT``).
    """
    try:
        payload = view.load_json(instruction_file)
    except (status.InfrastructureError, ValueError) as exc:
        raise status.DataDefectError(
            f"missing segmented instruction file: {instruction_file} ({exc})",
            reason_code=status.MISSING_REQUIRED_ASSET,
            observed={"instruction_file": instruction_file},
            suggestion=(
                f"provide the segmented instruction file {instruction_file}"
            ),
        ) from exc

    if not isinstance(payload, Mapping):
        raise status.DataDefectError(
            f"{instruction_file} must be a JSON object,"
            f" got {type(payload).__name__}",
            reason_code=status.DATA_DEFECT,
            suggestion=(
                "make sure the instruction file top level is a JSON object"
            ),
        )

    if caption_key not in payload:
        raise status.DataDefectError(
            f"{instruction_file} lacks caption key {caption_key!r},"
            f" present keys: {sorted(payload.keys())}",
            reason_code=status.MISSING_REQUIRED_ASSET,
            suggestion=(
                f"make sure the instruction file contains key {caption_key}"
            ),
        )

    slices = payload[caption_key]
    if not isinstance(slices, list) or not slices:
        raise status.DataDefectError(
            f"{caption_key} must be a non-empty list, "
            f"got {type(slices).__name__}",
            reason_code=status.DATA_DEFECT,
            suggestion=f"make sure {caption_key} is a list of segment entries",
        )
    return slices


def _parse_slice(
    item: Any, index: int, caption_key: str
) -> tuple[str, int, int]:
    """Validates one segment and returns its instruction and frame range.

    Args:
        item: Segment as read from the instruction file.
        index: Position of the segment in the list, used in errors.
        caption_key: Key of the segment list, used in errors.

    Returns:
        A `(instruction, start_frame, end_frame)` tuple with the stripped
        instruction text and the closed frame range.

    Raises:
        status.DataDefectError: If the segment is not an object, lacks a
            field, has non-integer frames or ends before it starts.
    """
    if not isinstance(item, Mapping):
        raise status.DataDefectError(
            f"{caption_key}[{index}] must be an object,"
            f" got {type(item).__name__}",
            reason_code=status.DATA_DEFECT,
            suggestion="make sure every slice entry is a dict",
        )
    missing = [key for key in _SLICE_FIELDS if key not in item]
    if missing:
        raise status.DataDefectError(
            f"{caption_key}[{index}] missing required fields: {missing}",
            reason_code=status.DATA_DEFECT,
            suggestion=(
                "each slice must provide instruction, start_frame, end_frame"
            ),
        )
    try:
        start_frame = int(item["start_frame"])
        end_frame = int(item["end_frame"])
    except (ValueError, TypeError) as exc:
        raise status.DataDefectError(
            f"{caption_key}[{index}] start_frame/end_frame must be "
            f"integers: {exc}",
            reason_code=status.DATA_DEFECT,
            suggestion="check the numeric type of frame indices",
        ) from exc

    if end_frame < start_frame:
        raise status.DataDefectError(
            f"{caption_key}[{index}] end_frame ({end_frame})"
            f" is less than start_frame ({start_frame})",
            reason_code=status.DATA_DEFECT,
            suggestion="make sure end_frame >= start_frame",
        )
    return str(item["instruction"]).strip(), start_frame, end_frame
