# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Synthetic data builders and contract-test helpers.

Operator and converter authors use these helpers to prove both the passing
and the failing branch of a check in continuous integration, without access
to real data.
"""

from __future__ import annotations

from collections.abc import Iterator
import hashlib
from importlib import metadata
import json
import os
import pathlib
from typing import TYPE_CHECKING, Any

import numpy as np

from audition import deps
from audition import protocols
from audition import reporting
from audition.formats import inputs

if TYPE_CHECKING:
    # pytest is a development dependency only.
    import pytest

DEFAULT_FRAMES = 120
DEFAULT_SIGNAL_WIDTH = 55

_DEFAULT_INTRINSIC = ((811.9, 0, 320), (0, 811.9, 240), (0, 0, 1))


def _tensor_dict(
    entries: dict[str, Any], n_frames: int, width: int
) -> dict[str, deps.torch.Tensor]:
    """Returns a zero tensor ``[n_frames, width]`` for every present entry.

    An entry whose value is None is left out on purpose; it stands for an
    asset that is missing from the episode.
    """
    tensors: dict[str, deps.torch.Tensor] = {}
    for name, value in entries.items():
        if value is None:
            continue
        tensors[name] = deps.torch.zeros(n_frames, width)
    return tensors


def _camera_entries(
    cameras: dict[str, Any], n_frames: int
) -> dict[str, dict[str, deps.torch.Tensor]]:
    """Builds the content of ``camera.pt`` from camera specifications."""
    entries: dict[str, dict[str, deps.torch.Tensor]] = {}
    for name, spec in cameras.items():
        if spec is None:
            continue
        intrinsic = deps.torch.as_tensor(
            spec.get("intrinsic", _DEFAULT_INTRINSIC), dtype=deps.torch.float64
        )
        entry: dict[str, deps.torch.Tensor] = {"intrinsic": intrinsic}
        if spec.get("extrinsic") is not None:
            extrinsic_frames = spec.get("extrinsic_frames", n_frames)
            entry["extrinsic"] = deps.torch.eye(
                4, dtype=deps.torch.float64
            ).repeat(extrinsic_frames, 1, 1)
        entries[name] = entry
    return entries


def make_mbdf_episode(
    dir_: str | os.PathLike[str],
    *,
    episode_id: str = "ep-000",
    n_frames: int = DEFAULT_FRAMES,
    signals: dict[str, Any] | None = None,
    cameras: dict[str, Any] | None = None,
    instruction: str = "Pick up the red block",
    defects: dict[str, Any] | None = None,
    schema_version: str = "0.0.1",
) -> pathlib.Path:
    """Builds a minimal valid MBDF episode directory.

    Args:
        dir_: Directory to create the episode in.
        episode_id: Identifier written to ``meta.json``.
        n_frames: Number of frames of every signal.
        signals: Signal names mapped to a specification. Every signal is a
            zero tensor of shape ``[n_frames, DEFAULT_SIGNAL_WIDTH]``. A None
            value leaves the signal out of ``state.pt`` and ``meta.json``.
            Defaults to ``endpose_left`` and ``endpose_right``.
        cameras: Camera names mapped to a specification with the optional
            keys ``intrinsic`` (3x3 matrix), ``extrinsic`` (any value other
            than None stores identity extrinsics) and ``extrinsic_frames``
            (number of extrinsic matrices, ``n_frames`` by default). A None
            value leaves the camera out. Defaults to one camera,
            ``cam_high``. When no camera remains, ``camera.pt`` and
            ``quality_manifest.json`` are not written.
        instruction: Task instruction written to ``meta.json``.
        defects: Entries written to ``state.pt`` after the signals, to add
            or overwrite data with deliberately defective values.
        schema_version: Schema version written to ``meta.json``.

    Returns:
        The episode directory.
    """
    episode_dir = pathlib.Path(dir_)
    episode_dir.mkdir(parents=True, exist_ok=True)
    signals = dict(signals or {"endpose_left": {}, "endpose_right": {}})
    state = _tensor_dict(signals, n_frames, DEFAULT_SIGNAL_WIDTH)
    if defects:
        state.update(
            {
                name: deps.torch.as_tensor(value)
                for name, value in defects.items()
            }
        )
    deps.torch.save(state, episode_dir / "state.pt")
    if cameras is None:
        cameras = {"cam_high": {"intrinsic": _DEFAULT_INTRINSIC}}
    camera_entries = _camera_entries(cameras, n_frames)
    if camera_entries:
        deps.torch.save(camera_entries, episode_dir / "camera.pt")
        # A compliant converter declares the intrinsic model; the intrinsics
        # check warns when the declaration is absent.
        (episode_dir / "quality_manifest.json").write_text(
            json.dumps(
                {
                    "camera_calibration": {
                        name: {"intrinsic_model": "pinhole"}
                        for name in camera_entries
                    }
                }
            ),
            encoding="utf-8",
        )
    meta = {
        "schema_version": schema_version,
        "episode_id": episode_id,
        "instruction": instruction,
        "signals": sorted(
            name for name in signals if signals[name] is not None
        ),
        "cameras": sorted(
            name for name in (cameras or {}) if cameras[name] is not None
        ),
        "frame_count": n_frames,
    }
    # meta.json is written last: its presence marks a complete episode.
    (episode_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return episode_dir


def make_mbdf_root(
    root: str | os.PathLike[str], *, n_episodes: int = 2, **episode_kw: Any
) -> pathlib.Path:
    """Builds a root directory with several episodes.

    The episodes are created in ``ep_000``, ``ep_001`` and so on. When there
    is more than one episode, the first two share the same ``episode_id``, so
    that tests can tell ``input_id`` and ``episode_id`` apart.

    Args:
        root: Root directory to create.
        n_episodes: Number of episodes.
        **episode_kw: Keyword arguments passed to `make_mbdf_episode`. An
            ``episode_id`` given here is used for the first two episodes.

    Returns:
        The root directory.
    """
    root = pathlib.Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for index in range(n_episodes):
        if index in (0, 1) and n_episodes > 1:
            episode_id = episode_kw.get("episode_id", "ep-000")
        else:
            episode_id = f"ep-{index:03d}"
        kwargs = dict(episode_kw)
        kwargs.pop("episode_id", None)
        make_mbdf_episode(
            root / f"ep_{index:03d}", episode_id=episode_id, **kwargs
        )
    return root


def _manifest_entries(directory: pathlib.Path) -> list[dict[str, Any]]:
    """Lists the files of a directory with their size and SHA-256 digest."""
    entries = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.name != "MANIFEST.json":
            entries.append(
                {
                    "path": str(path.relative_to(directory)),
                    "size": path.stat().st_size,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    return entries


class FakeFmtConverter(protocols.Converter):
    """Reference converter for a made-up source format.

    It shows the smallest valid shape of a converter and lets tests prove
    that the framework is open to new formats. A source episode is any
    directory that contains a ``data.fake`` file.
    """

    converter_id = "fakefmt-to-mbdf"
    source_format = "fakefmt"
    version = "0.1.0"
    emits_mbdf_schema = "0.0.1"
    source_view_api = "fakefmt-view@1"

    def matches(self, uri: str) -> bool:
        """Returns whether a directory is an episode of the fake format."""
        return (pathlib.Path(uri) / "data.fake").exists()

    def iter_episodes(
        self, root: str, params: dict[str, Any]
    ) -> Iterator[inputs.EpisodeInput]:
        """Yields the episodes directly below a root, sorted by name."""
        for episode_dir in sorted(pathlib.Path(root).iterdir()):
            if episode_dir.is_dir() and (episode_dir / "data.fake").exists():
                yield inputs.EpisodeInput(
                    input_id=episode_dir.name,
                    episode_id=episode_dir.name,
                    uri=str(episode_dir),
                    format=self.source_format,
                )

    def open_view(
        self, episode: inputs.EpisodeInput, params: dict[str, Any]
    ) -> protocols.EpisodeView:
        """Raises `NotImplementedError`; the example has no source view."""
        raise NotImplementedError(
            "this example converter does not implement a source view"
        )

    def convert(
        self,
        episode: inputs.EpisodeInput,
        output_dir: pathlib.Path,
        params: dict[str, Any],
    ) -> reporting.ConversionReport:
        """Writes a synthetic MBDF episode for a source episode.

        Args:
            episode: Source episode.
            output_dir: Directory that receives the MBDF product.
            params: Resolved conversion parameters, copied into the report.

        Returns:
            A completed conversion report that lists the written files.
        """
        product_dir = pathlib.Path(output_dir)
        product_dir.mkdir(parents=True, exist_ok=True)
        make_mbdf_episode(product_dir, episode_id=episode.episode_id)
        (product_dir / "data.txt").write_text(
            f"converted:{pathlib.Path(episode.uri).name}", encoding="utf-8"
        )
        return reporting.ConversionReport(
            episode_id=episode.episode_id,
            converter={
                "converter_id": self.converter_id,
                "distribution": "audition-conv-fakefmt",
                "version": self.version,
                "source_format": self.source_format,
                "target_format": "mbdf",
                "selected_by": "explicit",
            },
            params=dict(params),
            execution_status="completed",
            mbdf_schema_version=self.emits_mbdf_schema,
            artifacts=_manifest_entries(product_dir),
        )


def _spec_default(property_spec: dict[str, Any]) -> Any:
    """Returns the declared default of a parameter, or one for its type."""
    if "default" in property_spec:
        return property_spec["default"]
    # Built on every call so that callers never share a mutable default.
    return {
        "string": "",
        "number": 0.0,
        "integer": 0,
        "boolean": False,
        "array": [],
        "object": {},
    }.get(property_spec.get("type"))


def assert_valid_operator(
    # The argument name is part of the public signature and is kept as is.
    OpClass: type,  # noqa: N803
    params: dict[str, Any] | None = None,
) -> None:
    """Asserts that an operator class honours the operator contract.

    The check covers the subclass relation, the class-level metadata, the
    default parameters, construction, `prepare` and `close`. The content of
    reports is validated at run time by `OperatorReport.validate` and by the
    framework.

    Args:
        OpClass: Operator class under test.
        params: Parameters to construct the operator with. Parameters that
            are not given take the default of the parameter specification.

    Raises:
        AssertionError: If the class violates the contract.
    """
    assert isinstance(OpClass, type) and issubclass(
        OpClass, protocols.Operator
    ), f"{OpClass!r} is not an Operator subclass"
    class_errors = protocols.validate_operator_class(OpClass)
    assert not class_errors, f"invalid class metadata: {class_errors}"
    spec = OpClass.params_spec()
    resolved = dict(params or {})
    for key, property_spec in spec.get("properties", {}).items():
        if key not in resolved:
            resolved[key] = _spec_default(property_spec)
    param_errors = protocols.validate_params_against_spec(resolved, spec)
    assert not param_errors, f"invalid default parameters: {param_errors}"
    operator = OpClass(resolved)
    operator.prepare(None)  # type: ignore[arg-type]
    operator.close()


def install_fake_entry_points(
    monkeypatch: pytest.MonkeyPatch,
    *,
    operators: dict[str, tuple[str, str]] | None = None,
    converters: dict[str, tuple[str, str]] | None = None,
) -> None:
    """Makes operator and converter classes look like installed plugins.

    The entry-point lookup of the registry is replaced for the duration of
    the test, so only the given classes are discovered.

    Args:
        monkeypatch: The pytest ``monkeypatch`` fixture.
        operators: Entry-point name mapped to ``(module path, class name)``
            for every fake operator.
        converters: The same mapping for fake converters.
    """
    # Imported here because only tests that fake entry points need the
    # registry.
    from audition.quality import registry

    def make(
        group: str, mapping: dict[str, tuple[str, str]] | None
    ) -> list[metadata.EntryPoint]:
        return [
            metadata.EntryPoint(name, f"{module}:{class_name}", group)
            for name, (module, class_name) in (mapping or {}).items()
        ]

    operator_points = make("audition.operators", operators)
    converter_points = make("audition.converters", converters)

    def fake_entry_points(
        group: str | None = None,
    ) -> list[metadata.EntryPoint]:
        return {
            "audition.operators": operator_points,
            "audition.converters": converter_points,
            "audition.suites": [],
        }.get(group, [])

    monkeypatch.setattr(registry, "entry_points", fake_entry_points)


def write_test_video(
    path: str | os.PathLike[str], frames: Any, fps: int = 30
) -> pathlib.Path:
    """Writes frames to an H.264 mp4 file.

    The video is encoded with ``qp=0``, which is nearly lossless, so that
    synthetic cases for video operators can rely on the pixel values.

    Args:
        path: File to write. Parent directories are created.
        frames: Frames of shape ``[N, H, W, 3]``, converted to ``uint8``.
            The height and the width must be even, as ``yuv420p`` requires.
        fps: Frame rate of the video.

    Returns:
        The path of the written file.
    """
    import av

    pixels = np.asarray(frames, dtype=np.uint8)
    video_path = pathlib.Path(path)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(video_path), "w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = pixels.shape[2]
        stream.height = pixels.shape[1]
        stream.pix_fmt = "yuv420p"
        stream.options = {"qp": "0"}
        for frame in pixels:
            video_frame = av.VideoFrame.from_ndarray(frame, format="rgb24")
            for packet in stream.encode(video_frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return video_path
