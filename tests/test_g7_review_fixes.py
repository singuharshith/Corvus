"""Regression tests for the requested G7 review fixes."""

from datetime import datetime
import json
from http.server import HTTPServer
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, build_opener, HTTPCookieProcessor, urlopen
import http.cookiejar

import yaml
from PIL import Image

from app.real_video import ClipSpec
from app import web as web_module
from app.web import _annotate_real_thumbnail, create_handler
from memory.db import FrameDatabase
from memory.index import index_frame
from memory.keyframe import KeyframeGate
from memory.queries import FrameQueryService
from memory.vectors import VectorStore
from perception.embedder import HashEmbedder
from perception.detection import FrameDetections, TrackedDetection
from perception.image_zones import ImageZone
from perception.mock import MockCaptioner
from sim.render import render_frame
from sim.schema import FrameInput, Telemetry
from fusion.zone_mapping import PROPERTY, zone_assignment, zone_for_point, zone_center


def make_frame(frame_id: str, text: str = "No security actor visible.") -> FrameInput:
    return FrameInput(
        frame_id=frame_id,
        ts=datetime(2026, 3, 1, 10, 0, int(frame_id[-2:])),
        image=f"frames/{frame_id}.png",
        frame_text=text,
        telemetry=Telemetry(
            x=18,
            y=43,
            alt=22,
            heading=0,
            gimbal_pitch=-60,
            battery=80,
            gps_hdop=0.8,
        ),
    )


def _telemetry(frame: FrameInput) -> Telemetry:
    assert frame.telemetry is not None
    return frame.telemetry


def test_empty_frame_still_gets_telemetry_zone():
    frame = make_frame("F000001")
    assert frame.frame_text == "No security actor visible."
    telemetry = _telemetry(frame)
    assert zone_for_point(telemetry.x, telemetry.y) == "main_gate"


def test_empty_actor_frames_are_indexed_into_each_telemetry_zone(tmp_path):
    database = FrameDatabase(tmp_path / "frames.db")
    captioner = MockCaptioner(seed=1, miss_rate=0, attribute_error_rate=0)
    gate = KeyframeGate(tau=0.35, max_gap_s=60)
    zone_counts: dict[str, int] = {}

    for index, zone_name in enumerate(PROPERTY["zones"]):
        frame = make_frame(f"F{index:06d}")
        frame.telemetry = _telemetry(frame).model_copy(
            update=dict(zip(("x", "y"), zone_center(zone_name)))
        )
        frame.frame_text = "No security actor visible."
        graph, _ = index_frame(database, captioner, HashEmbedder(), gate, frame)
        assert not graph.objects
        record = database.get_frame(frame.frame_id)
        assert record is not None
        zone = record["zone"]
        zone_counts[zone] = zone_counts.get(zone, 0) + 1

    assert zone_counts == {zone_name: 1 for zone_name in PROPERTY["zones"]}
    assert "unknown" not in zone_counts


def test_transit_gap_gets_nearest_zone_with_lower_confidence():
    zone, confidence = zone_assignment(7.0, 11.0)
    assert zone == "dock"
    assert 0 < confidence < 1


def test_point_outside_property_remains_unknown():
    assert zone_assignment(-100.0, -100.0) == ("unknown", 0.0)


def test_non_keyframe_points_to_last_keyframe_and_has_no_vector(tmp_path):
    database = FrameDatabase(tmp_path / "frames.db")
    vectors = VectorStore(tmp_path / "vectors.jsonl")
    gate = KeyframeGate(tau=0.35, max_gap_s=60)
    captioner = MockCaptioner(miss_rate=0)
    embedder = HashEmbedder()

    first = make_frame("F000001")
    _, first_is_keyframe = index_frame(database, captioner, embedder, gate, first, vectors)
    second = make_frame("F000002")
    _, second_is_keyframe = index_frame(database, captioner, embedder, gate, second, vectors)

    first_row = database.get_frame(first.frame_id)
    second_row = database.get_frame(second.frame_id)
    assert first_row is not None
    assert second_row is not None
    assert first_is_keyframe
    assert not second_is_keyframe
    assert first_row["is_keyframe"] == 1
    assert second_row["is_keyframe"] == 0
    assert first_row["key_ref"] == first.frame_id
    assert second_row["key_ref"] == first.frame_id
    assert first_row["zone"] == "main_gate"
    assert set(vectors.vectors) == {first.frame_id}


def test_stale_non_keyframe_vector_is_removed(tmp_path):
    vector_path = tmp_path / "vectors.jsonl"
    store = VectorStore(vector_path)
    store.add("F000001", [1.0, 0.0])
    store.remove("F000001")
    assert store.vectors == {}
    assert vector_path.read_text(encoding="utf-8") == ""


def test_default_detection_query_excludes_empty_frames(tmp_path):
    database = FrameDatabase(tmp_path / "frames.db")
    captioner = MockCaptioner(seed=1, miss_rate=0, attribute_error_rate=0)
    empty = make_frame("F000001")
    person = make_frame("F000002", "Person standing at main gate.")
    database.index_frame(empty, captioner.describe(empty), zone="main_gate")
    database.index_frame(person, captioner.describe(person), zone="main_gate")

    rows = FrameQueryService(database).query(detections_only=True)
    assert [row.frame_id for row in rows] == [person.frame_id]


def test_scenario_class_zone_and_time_filters_compose(tmp_path):
    database = FrameDatabase(tmp_path / "frames.db")
    captioner = MockCaptioner(seed=1, miss_rate=0, attribute_error_rate=0)
    frame = make_frame("S02_midnight_loiter:F000002", "Person standing at main gate.")
    database.index_frame(frame, captioner.describe(frame), zone="main_gate")
    rows = FrameQueryService(database).query(
        object="person",
        zone="main_gate",
        scenario="S02_midnight_loiter",
        start=datetime(2026, 3, 1, 10, 0, 0),
        end=datetime(2026, 3, 1, 10, 1, 0),
        detections_only=True,
    )
    assert [row.frame_id for row in rows] == [frame.frame_id]


def test_detection_queries_can_show_newest_frames_first(tmp_path):
    database = FrameDatabase(tmp_path / "frames.db")
    captioner = MockCaptioner(seed=1, miss_rate=0, attribute_error_rate=0)
    older = make_frame("F000001", "Person at main gate.")
    newer = make_frame("F000002", "Car at driveway.")
    newer.ts = older.ts.replace(minute=1)
    database.index_frame(older, captioner.describe(older), zone="main_gate")
    database.index_frame(newer, captioner.describe(newer), zone="driveway")

    rows = FrameQueryService(database).query(detections_only=True, newest_first=True)

    assert [row.frame_id for row in rows] == [newer.frame_id, older.frame_id]


def test_frame_detail_persists_scene_graph_and_telemetry(tmp_path):
    database = FrameDatabase(tmp_path / "frames.db")
    frame = make_frame("F000001", "Blue Ford F150 truck parked at garage.")
    graph = MockCaptioner(seed=1, miss_rate=0, attribute_error_rate=0).describe(frame)
    database.index_frame(frame, graph, zone="garage")

    detail = database.get_frame(frame.frame_id)
    assert detail is not None
    scene_graph = json.loads(detail["scene_graph_json"])
    telemetry = json.loads(detail["telemetry_json"])
    assert scene_graph["objects"][0]["cls"] == "truck"
    assert telemetry["battery"] == 80
    assert detail["zone"] == "garage"


def test_database_migrates_legacy_simulated_telemetry_provenance(tmp_path):
    database_path = tmp_path / "legacy.db"
    database = FrameDatabase(database_path)
    legacy_telemetry = _telemetry(make_frame("F000001")).model_dump(
        exclude={"provenance"}
    )
    database.connection.execute(
        """
        INSERT INTO frames(frame_id, ts, image, caption, telemetry_json)
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            "F000001",
            "2026-03-01T10:00:01",
            "frames/F000001.png",
            "Empty scene",
            json.dumps(legacy_telemetry),
        ),
    )
    database.connection.commit()
    database.close()

    migrated = FrameDatabase(database_path)
    frame = migrated.get_frame("F000001")
    assert frame is not None
    assert json.loads(frame["telemetry_json"])["provenance"] == "sim_telemetry"
    migrated.close()


def test_renderer_draws_property_and_drone_marker(tmp_path):
    frame = make_frame("F000001", "Blue Ford F150 truck parked at garage.")
    image_path = tmp_path / "render.png"
    render_frame(frame, image_path)

    from PIL import Image

    image = Image.open(image_path).convert("RGB")
    colors = image.getcolors(maxcolors=1000000)
    assert image.size == (500, 400)
    assert colors is not None and len(colors) > 5
    assert image.getpixel((499, 150)) == (203, 213, 225)
    assert image.getpixel((0, 365)) == (203, 213, 225)
    telemetry = _telemetry(frame)
    drone_pixel = image.getpixel((int(telemetry.x * 4.8 + 10), int(390 - telemetry.y * 4.8)))
    assert drone_pixel != (203, 213, 225)


def test_real_thumbnail_draws_zone_polygon_and_track_id_box():
    image = Image.new("RGB", (100, 100), (0, 0, 0))
    zones = [
        ImageZone(
            name="main_gate",
            polygon=[(0.1, 0.1), (0.4, 0.1), (0.4, 0.4), (0.1, 0.4)],
            sensitivity=1,
        )
    ]
    detections = [
        TrackedDetection(
            cls="car",
            detector_class="car",
            bbox=(60, 60, 90, 90),
            confidence=0.9,
            track_id=7,
            zone="driveway",
        )
    ]

    annotated = _annotate_real_thumbnail(image, detections, zones)

    assert annotated.getpixel((10, 10)) == (245, 190, 70)
    assert annotated.getpixel((60, 60)) == (70, 220, 150)


def test_real_frame_route_serves_annotated_thumbnail(tmp_path, monkeypatch):
    monkeypatch.setattr(web_module, "ROOT", tmp_path)
    clip_root = tmp_path / "data" / "real" / "processed" / "gate"
    frame_dir = clip_root / "frames"
    frame_dir.mkdir(parents=True)
    original = Image.new("RGB", (100, 100), (0, 0, 0))
    original.save(frame_dir / "F000001.jpg")
    detection = TrackedDetection(
        cls="car",
        detector_class="car",
        bbox=(60, 60, 90, 90),
        confidence=0.9,
        track_id=7,
        zone="driveway",
    )
    record = FrameDetections(
        frame_id="gate:F000001",
        ts=datetime(2026, 3, 1, 10, 0),
        width=100,
        height=100,
        detections=[detection],
    )
    (clip_root / "live_detections.jsonl").write_text(
        record.model_dump_json() + "\n",
        encoding="utf-8",
    )
    zones_dir = tmp_path / "data" / "real" / "zones"
    zones_dir.mkdir(parents=True)
    (zones_dir / "gate.yaml").write_text(
        "zones:\n"
        "  - name: main_gate\n"
        "    polygon: [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]]\n"
        "    sensitivity: 1\n",
        encoding="utf-8",
    )

    server = HTTPServer(("127.0.0.1", 0), create_handler(FrameDatabase(":memory:")))
    base_url = f"http://127.0.0.1:{server.server_port}"
    result: dict[str, bytes] = {}

    def request() -> None:
        with urlopen(
            base_url + "/frame?clip=gate&frame=F000001",
            timeout=5,
        ) as response:
            result["body"] = response.read()

    client = Thread(target=request)
    try:
        client.start()
        server.handle_request()
        client.join(timeout=5)
        assert not client.is_alive()
    finally:
        server.server_close()

    from io import BytesIO
    from PIL import ImageChops

    preview = Image.open(BytesIO(result["body"])).convert("RGB")
    assert ImageChops.difference(original, preview).getbbox() is not None


def test_alerts_are_persisted_and_queryable(tmp_path):
    database = FrameDatabase(tmp_path / "frames.db")
    database.add_alert(
        alert_id="A001",
        alert_type="loitering",
        severity="HIGH",
        zone="main_gate",
        ts="2026-03-01T10:00:00",
        frame_id="F00001",
        detail="Person remained in the restricted zone.",
    )
    rows = database.list_alerts()
    assert len(rows) == 1
    assert rows[0]["alert_id"] == "A001"


def test_dashboard_filters_default_detections_and_exposes_detail(tmp_path):
    database = FrameDatabase(tmp_path / "dashboard.db")
    captioner = MockCaptioner(seed=1, miss_rate=0, attribute_error_rate=0)
    empty = make_frame("S02_midnight_loiter:F000001")
    person = make_frame("S02_midnight_loiter:F000002", "Person standing at main gate.")
    person.assumed_wallclock = True
    database.index_frame(empty, captioner.describe(empty), zone="main_gate")
    database.index_frame(person, captioner.describe(person), zone="main_gate")

    server = HTTPServer(("127.0.0.1", 0), create_handler(database))
    base_url = f"http://127.0.0.1:{server.server_port}"

    def get_json(path: str) -> dict:
        result: dict = {}

        def request() -> None:
            with urlopen(base_url + path, timeout=5) as response:
                result.update(json.loads(response.read().decode("utf-8")))

        client = Thread(target=request)
        client.start()
        server.handle_request()
        client.join(timeout=5)
        assert not client.is_alive()
        return result

    try:
        results = get_json("/api/frames?scenario=S02_midnight_loiter&class=person&zone=main_gate")
        assert [row["frame_id"] for row in results["frames"]] == [person.frame_id]
        assert results["median_query_latency_ms"] >= 0

        detail = get_json(f"/api/frame?frame_id={person.frame_id}")
        assert json.loads(detail["scene_graph_json"])["objects"][0]["cls"] == "person"
        assert json.loads(detail["telemetry_json"])["battery"] == 80
        assert detail["assumed_wallclock"] == 1
        assert detail["provenance"] == "sim_mock"
        stats = get_json("/api/stats")
        assert stats["provenance_mix"]["sim_telemetry"] == 2
        assert stats["median_query_latency_ms"] >= 0
        assert "Median query latency" in web_module.PAGE
    finally:
        server.server_close()


def test_dashboard_blocks_groq_questions_without_clip_consent(tmp_path, monkeypatch):
    monkeypatch.setattr(web_module, "ROOT", tmp_path)
    real_dir = tmp_path / "data" / "real"
    real_dir.mkdir(parents=True)
    clip = ClipSpec(
        name="gate",
        file="gate.mp4",
        source_site="Pexels",
        creator="Generated test fixture",
        url="https://www.pexels.com/videos/",
        license="Test-only; not product footage",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        attribution_text="Generated test fixture, CC BY 4.0.",
        wallclock_start="2026-03-01T23:58:00+05:30",
        assumed_wallclock=True,
        one_line_ground_truth="Generated endpoint test fixture.",
        groq_consent=False,
        zones=[],
    )
    (real_dir / "clips.yaml").write_text(
        yaml.safe_dump({"clips": [clip.model_dump(mode="json")]}),
        encoding="utf-8",
    )
    server = HTTPServer(("127.0.0.1", 0), create_handler(FrameDatabase(":memory:")))
    request_data = json.dumps({"question": "show all truck events", "clip": "gate"}).encode()
    request = Request(
        f"http://127.0.0.1:{server.server_port}/api/ask",
        data=request_data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    result: dict = {}

    def send_request() -> None:
        try:
            with urlopen(request, timeout=5) as response:
                result["status"] = response.status
                result["body"] = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            result["status"] = error.code
            result["body"] = json.loads(error.read().decode("utf-8"))

    client = Thread(target=send_request)
    try:
        client.start()
        server.handle_request()
        client.join(timeout=5)
        assert not client.is_alive()
    finally:
        server.server_close()

    assert result["status"] == 403
    assert "groq_consent is false" in result["body"]["error"]


def test_dashboard_groq_key_is_per_browser_session_not_returned(tmp_path):
    server = HTTPServer(("127.0.0.1", 0), create_handler(FrameDatabase(":memory:")))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    cookie_jar = http.cookiejar.CookieJar()
    opener = build_opener(HTTPCookieProcessor(cookie_jar))

    try:
        configure = Request(
            base_url + "/api/groq/configure",
            data=json.dumps({"api_key": "gsk_test_browser_only"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(configure, timeout=5) as response:
            configure_body = json.loads(response.read().decode("utf-8"))
        assert configure_body == {"configured": True}
        assert "gsk_test_browser_only" not in json.dumps(configure_body)

        with opener.open(base_url + "/api/groq/status", timeout=5) as response:
            status_body = json.loads(response.read().decode("utf-8"))
        assert status_body == {"configured": True}

        clear = Request(
            base_url + "/api/groq/configure",
            method="DELETE",
        )
        with opener.open(clear, timeout=5) as response:
            assert response.status == 204

        with opener.open(base_url + "/api/groq/status", timeout=5) as response:
            cleared_body = json.loads(response.read().decode("utf-8"))
        assert cleared_body == {"configured": False}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
