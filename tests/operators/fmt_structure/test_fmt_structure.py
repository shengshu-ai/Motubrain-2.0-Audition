# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Contract and verdict tests for FMT-001, FMT-006 and FMT-008.

The operators run before conversion and read a duck-typed MCAP source view.
"""

from typing import Any

import pytest

from audition import protocols
from audition import reporting
from audition import status
from audition.converters.mcap import view as mcap_view
from audition.operators.fmt_structure import fmt001
from audition.operators.fmt_structure import fmt006
from audition.operators.fmt_structure import fmt008
from audition.tools import testing
from tests.operators.fmt_structure import helpers

EGO_TOPICS = {
    "video": ["/head-camera/image-raw"],
    "keypoints": ["/left-wrist-mano", "/right-wrist-mano"],
    "imu": "/imu",
    "camera_quaternions": "/imu",
}
EGO_TABLE = {
    "/head-camera/image-raw": helpers.channel(10, "foxglove.CompressedVideo"),
    "/left-wrist-mano": helpers.channel(10, "demo_protos.HandPose"),
    "/right-wrist-mano": helpers.channel(10, "demo_protos.HandPose"),
    "/imu": helpers.channel(60, "demo_protos.Imu"),
    "/annotation": helpers.channel(10, "demo_protos.TextAnnotation"),
}
ROBOT_TABLE = {
    "/cam/head": helpers.channel(5, "sensor_msgs/msg/CompressedImage"),
    "/cam/wrist": helpers.channel(5, "sensor_msgs/msg/CompressedImage"),
    "/arm_left/js": helpers.channel(20, "demo_msgs/msg/JointState"),
    "/arm_right/js": helpers.channel(20, "demo_msgs/msg/JointState"),
    "/arm_left/cmd": helpers.channel(8, "demo_msgs/msg/JointCommand"),
}
VIDEO_TOPICS = {"video": {"head": "/cam/head"}}

EPISODE_OPERATORS = [
    (fmt001.MetadataSourceMatchCheck, {"required_sources": ["video"]}),
    (fmt006.SourceLengthShapeCheck, {}),
    (fmt008.EncodedVideoPacketCheck, {}),
]


def run(
    operator_class: type[protocols.Operator],
    params: dict[str, Any],
    ctx: protocols.EvaluationContext,
) -> reporting.OperatorReport:
    return operator_class(params).evaluate(ctx)


@pytest.mark.parametrize("operator_class,params", EPISODE_OPERATORS)
def test_contract(operator_class, params):
    testing.assert_valid_operator(operator_class, params)
    assert operator_class.stage == "pre_convert"
    assert operator_class.scope == "episode"
    assert set(operator_class.supported_formats) == {"mcap"}


@pytest.mark.parametrize("operator_class,params", EPISODE_OPERATORS)
def test_no_source_view_not_applicable(operator_class, params):
    report = run(
        operator_class, params, helpers.make_ctx(params, source_view=None)
    )
    assert report.execution_status == "not_applicable"
    assert report.reason_code == "NOT_APPLICABLE"
    assert report.validate() == []


def test_fmt001_required_sources_is_required():
    spec = fmt001.MetadataSourceMatchCheck.params_spec()
    assert "required_sources" in spec["required"]
    assert spec["properties"]["required_sources"]["minItems"] == 1


class TestFmt001:
    def test_pass_roles_and_topics(self):
        view = helpers.FakeMcapView(EGO_TABLE, EGO_TOPICS)
        params = {"required_sources": ["video", "keypoints", "/imu"]}
        report = run(
            fmt001.MetadataSourceMatchCheck,
            params,
            helpers.make_ctx(params, source_view=view),
        )
        assert (report.execution_status, report.verdict) == (
            "completed",
            "pass",
        )
        assert report.validate() == []

    def test_missing_topic_fails(self):
        table = {
            topic: entry
            for topic, entry in EGO_TABLE.items()
            if topic != "/right-wrist-mano"
        }
        view = helpers.FakeMcapView(table, EGO_TOPICS)
        params = {"required_sources": ["keypoints"]}
        with pytest.raises(status.DataDefectError) as excinfo:
            run(
                fmt001.MetadataSourceMatchCheck,
                params,
                helpers.make_ctx(params, source_view=view),
            )
        assert excinfo.value.reason_code == "FMT_SOURCE_MISSING_REQUIRED"
        assert excinfo.value.observed["missing"][0]["source"] == "keypoints"
        assert (
            "/right-wrist-mano"
            in excinfo.value.observed["missing"][0]["unmatched"]
        )

    def test_zero_message_topic_is_present_but_invalid(self):
        table = dict(EGO_TABLE, **{"/imu": helpers.channel(0)})
        params = {"required_sources": ["/imu"]}
        with pytest.raises(status.DataDefectError) as excinfo:
            run(
                fmt001.MetadataSourceMatchCheck,
                params,
                helpers.make_ctx(
                    params,
                    source_view=helpers.FakeMcapView(table, EGO_TOPICS),
                ),
            )
        assert excinfo.value.reason_code == "DATA_DEFECT"

    def test_unknown_role_without_preset_is_review(self):
        params = {"required_sources": ["video"]}
        with pytest.raises(status.EvidenceInsufficientError):
            run(
                fmt001.MetadataSourceMatchCheck,
                params,
                helpers.make_ctx(
                    params, source_view=helpers.FakeMcapView(EGO_TABLE, None)
                ),
            )

    def test_extra_sources_rejected_when_disallowed(self):
        params = {
            "required_sources": ["video", "keypoints", "imu"],
            "allow_extra_sources": False,
        }
        with pytest.raises(status.DataDefectError) as excinfo:
            run(
                fmt001.MetadataSourceMatchCheck,
                params,
                helpers.make_ctx(
                    params,
                    source_view=helpers.FakeMcapView(EGO_TABLE, EGO_TOPICS),
                ),
            )
        assert excinfo.value.reason_code == "FMT_SOURCE_UNEXPECTED"
        assert excinfo.value.observed["extra"] == ["/annotation"]

    def test_corrupt_mcap_is_structured(self, tmp_path):
        path = tmp_path / "bad.mcap"
        path.write_bytes(b"not an mcap at all")
        view = mcap_view.McapView(str(path), "bad", {"preset": "auto"})
        params = {"required_sources": ["/imu"]}
        with pytest.raises(
            (status.DataDefectError, status.EvidenceInsufficientError)
        ):
            run(
                fmt001.MetadataSourceMatchCheck,
                params,
                helpers.make_ctx(params, source_view=view),
            )


class TestFmt006:
    def test_mcap_no_groups_pass(self):
        report = run(
            fmt006.SourceLengthShapeCheck,
            {},
            helpers.make_ctx(
                {}, source_view=helpers.FakeMcapView(EGO_TABLE, EGO_TOPICS)
            ),
        )
        assert report.verdict == "pass"
        assert report.observed["groups_checked"] == 0

    def test_mcap_shared_axis_group(self):
        params = {
            "shared_axis_groups": [["keypoints", "/head-camera/image-raw"]]
        }
        report = run(
            fmt006.SourceLengthShapeCheck,
            params,
            helpers.make_ctx(
                params,
                source_view=helpers.FakeMcapView(EGO_TABLE, EGO_TOPICS),
            ),
        )
        assert report.verdict == "pass"
        table = dict(EGO_TABLE, **{"/right-wrist-mano": helpers.channel(9)})
        view = helpers.FakeMcapView(table, EGO_TOPICS)
        with pytest.raises(status.DataDefectError) as excinfo:
            run(
                fmt006.SourceLengthShapeCheck,
                params,
                helpers.make_ctx(params, source_view=view),
            )
        assert excinfo.value.reason_code == "FMT_SHAPE_LENGTH_MISMATCH"
        tolerant = dict(params, dimension_tolerance=1)
        assert (
            run(
                fmt006.SourceLengthShapeCheck,
                tolerant,
                helpers.make_ctx(tolerant, source_view=view),
            ).verdict
            == "pass"
        )

    def test_mcap_group_missing_member_review(self):
        params = {"shared_axis_groups": [["/imu", "/nope"]]}
        with pytest.raises(status.EvidenceInsufficientError):
            run(
                fmt006.SourceLengthShapeCheck,
                params,
                helpers.make_ctx(
                    params,
                    source_view=helpers.FakeMcapView(EGO_TABLE, EGO_TOPICS),
                ),
            )


class PackedView:
    """Source view that reports packed byte video sources."""

    format = "mcap"

    def __init__(self, packed: list[dict]):
        self._packed = packed

    def packed_video_sources(self) -> list[dict]:
        return self._packed


def _video_view(
    messages: list[dict],
    count: int | None = None,
    schema: str = "sensor_msgs/msg/CompressedImage",
) -> helpers.FakeMcapView:
    table = {
        "/cam/head": helpers.channel(
            len(messages) if count is None else count, schema
        )
    }
    return helpers.FakeMcapView(table, VIDEO_TOPICS, {"/cam/head": messages})


class TestFmt008:
    def test_mcap_pass(self):
        messages = [{"format": "jpeg", "data": b"\xff\xd8abc"}] * 3
        report = run(
            fmt008.EncodedVideoPacketCheck,
            {},
            helpers.make_ctx({}, source_view=_video_view(messages)),
        )
        assert report.verdict == "pass"
        assert report.observed["sources"][0]["packets"] == 3

    def test_mcap_empty_packet(self):
        messages = [
            {"format": "jpeg", "data": b"abc"},
            {"format": "jpeg", "data": b""},
        ]
        with pytest.raises(status.DataDefectError) as excinfo:
            run(
                fmt008.EncodedVideoPacketCheck,
                {},
                helpers.make_ctx({}, source_view=_video_view(messages)),
            )
        assert excinfo.value.reason_code == "FMT_VIDEO_PACKET_CORRUPTED"
        assert excinfo.value.observed["problems"][0]["kind"] == "empty_packets"

    def test_mcap_index_count_mismatch(self):
        messages = [{"format": "h265", "data": b"abc"}] * 2
        with pytest.raises(status.DataDefectError) as excinfo:
            run(
                fmt008.EncodedVideoPacketCheck,
                {},
                helpers.make_ctx(
                    {}, source_view=_video_view(messages, count=3)
                ),
            )
        assert (
            excinfo.value.observed["problems"][0]["kind"]
            == "index_count_mismatch"
        )

    def test_mcap_encoding_undeclared_or_mixed(self):
        messages = [
            {"format": "jpeg", "data": b"a"},
            {"format": "png", "data": b"b"},
        ]
        with pytest.raises(status.DataDefectError) as excinfo:
            run(
                fmt008.EncodedVideoPacketCheck,
                {},
                helpers.make_ctx({}, source_view=_video_view(messages)),
            )
        assert (
            excinfo.value.observed["problems"][0]["kind"]
            == "encoding_inconsistent"
        )
        messages = [{"format": "", "data": b"a"}]
        with pytest.raises(status.DataDefectError) as excinfo:
            run(
                fmt008.EncodedVideoPacketCheck,
                {},
                helpers.make_ctx({}, source_view=_video_view(messages)),
            )
        assert (
            excinfo.value.observed["problems"][0]["kind"]
            == "encoding_undeclared"
        )

    def test_mcap_no_video_role_not_applicable(self):
        report = run(
            fmt008.EncodedVideoPacketCheck,
            {},
            helpers.make_ctx(
                {},
                source_view=helpers.FakeMcapView(
                    ROBOT_TABLE, {"joint_states": {}}
                ),
            ),
        )
        assert report.execution_status == "not_applicable"

    def test_packed_sources(self):
        consistent = [
            {
                "name": "cam",
                "data_size": 6,
                "sizes": [1, 2, 3],
                "encoding": "jpeg",
            }
        ]
        report = run(
            fmt008.EncodedVideoPacketCheck,
            {},
            helpers.make_ctx({}, source_view=PackedView(consistent)),
        )
        assert report.verdict == "pass"
        wrong_sum = [
            {
                "name": "cam",
                "data_size": 7,
                "sizes": [1, 2, 3],
                "encoding": "jpeg",
            }
        ]
        with pytest.raises(status.DataDefectError) as excinfo:
            run(
                fmt008.EncodedVideoPacketCheck,
                {},
                helpers.make_ctx({}, source_view=PackedView(wrong_sum)),
            )
        assert (
            excinfo.value.observed["problems"][0]["kind"]
            == "payload_sum_mismatch"
        )
        params = {"verify_payload_sum": False}
        assert (
            run(
                fmt008.EncodedVideoPacketCheck,
                params,
                helpers.make_ctx(params, source_view=PackedView(wrong_sum)),
            ).verdict
            == "pass"
        )
        negative = [
            {
                "name": "cam",
                "data_size": 0,
                "sizes": [1, -1],
                "encoding": "jpeg",
            }
        ]
        with pytest.raises(status.DataDefectError) as excinfo:
            run(
                fmt008.EncodedVideoPacketCheck,
                {},
                helpers.make_ctx({}, source_view=PackedView(negative)),
            )
        assert excinfo.value.observed["problems"][0]["kind"] == "negative_sizes"

    def test_packed_size_key_required(self):
        no_size_key = [
            {"name": "cam", "data_size": 6, "sizes": None, "encoding": "jpeg"}
        ]
        with pytest.raises(status.DataDefectError) as excinfo:
            run(
                fmt008.EncodedVideoPacketCheck,
                {},
                helpers.make_ctx({}, source_view=PackedView(no_size_key)),
            )
        assert (
            excinfo.value.observed["problems"][0]["kind"] == "size_key_missing"
        )
        params = {"require_size_key": False}
        assert (
            run(
                fmt008.EncodedVideoPacketCheck,
                params,
                helpers.make_ctx(params, source_view=PackedView(no_size_key)),
            ).verdict
            == "pass"
        )
