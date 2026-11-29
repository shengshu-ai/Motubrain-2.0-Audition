# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from types import SimpleNamespace

import numpy as np

from audition import DataRef


def test_lerobot_numeric_columns_use_the_same_data_contract(
    tmp_path, monkeypatch
):
    from audition.converters.lerobot.view import LerobotView

    v = LerobotView(str(tmp_path / "ep.parquet"), "ep")
    monkeypatch.setattr(v, "columns", lambda: ["position", "timestamp"])
    monkeypatch.setattr(
        v,
        "features",
        lambda: {
            "position": {"dtype": "float32"},
            "timestamp": {"dtype": "float64"},
        },
    )
    monkeypatch.setattr(
        v,
        "read_column",
        lambda name: (
            np.array([1.0, np.nan, 2.0])
            if name == "position"
            else np.array([0.2, 0.1, 0.1])
        ),
    )
    assert DataRef("signal", "position") in v.list_data("signal")
    assert np.isnan(v.read_data(DataRef("signal", "position")).value[1])
    time = v.read_data(DataRef("timeline", "timestamp")).value
    assert time["timestamp_ns"] == [0.2, 0.1, 0.1] and time["unit"] == "s"
    assert time["is_sensor_timestamp"] is False


def test_mcap_log_clock_preserves_record_order_and_numeric_fields(
    tmp_path, monkeypatch
):
    from audition.converters.mcap import decode
    from audition.converters.mcap.view import McapView

    path = tmp_path / "ep.mcap"
    path.write_bytes(b"test")
    v = McapView(str(path), "ep", {})
    v._table = {"/joint": {"message_count": 3}}

    def messages(*args, **kwargs):
        assert kwargs["log_time_order"] is False
        for t, x in [(9, 1.0), (3, float("nan")), (3, 2.0)]:
            yield SimpleNamespace(
                log_time_ns=t,
                sequence=0,
                message=SimpleNamespace(position=[x, 1.0]),
            )

    monkeypatch.setattr(decode, "iter_decoded", messages)
    ref = DataRef("signal", "/joint", ("position",))
    assert ref in v.list_data("signal")
    assert np.isnan(v.read_data(ref).value[1, 0])
    tl = v.read_data(DataRef("timeline", "/joint")).value
    assert tl["timestamp_ns"] == [9, 3, 3]
    assert tl["clock_id"] == "mcap_log_time" and not tl["is_sensor_timestamp"]


def test_data_bindings_round_trip_and_affect_fingerprint():
    from audition.quality.plan import InspectionPlan
    from audition.quality.plan import PlannedOperator

    p = InspectionPlan(
        "p",
        "1",
        operators=[PlannedOperator("finite", "EXT-030")],
        data_bindings={"mcap": {"signal": {"position": "qpos"}}},
    )
    assert (
        InspectionPlan.from_dict(p.to_dict()).data_bindings == p.data_bindings
    )
    from audition.quality.runner import _plan_fingerprint

    before = _plan_fingerprint([], [], p.to_dict())
    p.data_bindings["mcap"]["signal"]["position"] = "different"
    assert _plan_fingerprint([], [], p.to_dict()) != before


def test_mcap_empty_or_text_repeated_fields_are_not_numeric():
    from audition.converters.mcap.data_access import _numeric_paths

    assert list(_numeric_paths({"tools": []})) == []
    assert list(_numeric_paths({"tools": ["Gripper"]})) == []
    assert list(_numeric_paths({"position": [1.0, 2.0]})) == [("position",)]


def test_mcap_ros2_slots_are_not_lost_as_an_empty_message():
    from audition.converters.mcap.data_access import _numeric_paths
    from audition.converters.mcap.data_access import _plain

    class RosMessage(SimpleNamespace):
        __slots__ = ("position",)

    message = RosMessage()
    message.position = [1.0, float("nan")]
    assert (
        vars(message) == {}
    )  # This is how mcap_ros2 dynamic messages store fields.
    value = _plain(message)
    assert list(_numeric_paths(value)) == [("position",)]
    assert np.isnan(value["position"][1])


def test_mcap_variable_arrays_keep_sparse_source_indices(tmp_path, monkeypatch):
    from audition.converters.mcap import decode
    from audition.converters.mcap.view import McapView

    v = McapView(str(tmp_path / "ep.mcap"), "ep", {})
    v._table = {"/tf": {"message_count": 3}}

    def messages(*args, **kwargs):
        for t, values in [
            (9, [1.0, 2.0]),
            (7, [3.0]),
            (7, [4.0, float("nan")]),
        ]:
            yield SimpleNamespace(
                topic="/tf",
                log_time_ns=t,
                message=SimpleNamespace(transforms=[{"x": x} for x in values]),
            )

    monkeypatch.setattr(decode, "iter_decoded", messages)
    ref = DataRef("signal", "/tf", ("transforms", 1, "x"))
    assert ref in v.list_data("signal")
    obj = v.read_data(ref)
    assert obj.value[0] == 2 and np.isnan(obj.value[1])
    timeline = v.read_data(
        DataRef("timeline", obj.descriptor.timeline_id)
    ).value
    assert timeline["source_index"] == [0, 2]
    assert timeline["timestamp_ns"] == [9, 7]


def test_direct_views_expose_per_instance_bindings(tmp_path):
    from audition.converters.lerobot.view import LerobotView
    from audition.converters.mcap.view import McapView
    from audition.formats.mbdf.view import MbdfView

    for view in (
        LerobotView(str(tmp_path), "e"),
        McapView(str(tmp_path), "e", {}),
    ):
        assert view.data_bindings == {}
    bindings = {"metadata": {"logical": "one.json"}}
    (tmp_path / "one.json").write_text('{"value":1}')
    (tmp_path / "two.json").write_text('{"value":2}')
    view = MbdfView(str(tmp_path), "e", data_bindings=bindings)
    bindings["metadata"]["logical"] = "two.json"
    assert view.data_bindings["metadata"]["logical"] == "one.json"
    ref = DataRef("metadata", "logical")
    assert view.read_data(ref).value == {"value": 1}
    view.data_bindings = {"metadata": {"logical": "two.json"}}
    assert view.read_data(ref).value == {"value": 2}
    assert MbdfView(str(tmp_path), "e").data_bindings == {}
