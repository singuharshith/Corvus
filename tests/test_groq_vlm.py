"""Groq vision adapter tests with a mocked HTTP boundary."""

from datetime import datetime, timezone
import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path
from urllib.error import HTTPError

from PIL import Image

from perception.detection import TrackedDetection
from perception.groq_vlm import GroqVLMCaptioner
from sim.schema import FrameInput


class MockResponse:
    def __init__(self, content: str):
        self.payload = json.dumps(
            {"choices": [{"message": {"content": content}}]}
        ).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def read(self):
        return self.payload


def _frame(root: Path, frame_id: str = "F000001") -> FrameInput:
    image_path = root / "frames" / "F000001.jpg"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    if not image_path.exists():
        Image.new("RGB", (32, 24), color=(40, 50, 60)).save(image_path)
    return FrameInput(
        frame_id=frame_id,
        ts=datetime(2026, 12, 1, 21, 0, tzinfo=timezone.utc),
        image="frames/F000001.jpg",
        frame_text="",
        source="real",
    )


def _detection() -> TrackedDetection:
    return TrackedDetection(
        cls="car",
        detector_class="car",
        bbox=(2, 3, 20, 18),
        confidence=0.93,
        track_id=4,
        zone="driveway",
    )


def _description(track_id: int = 4) -> str:
    return json.dumps(
        {
            "objects": [
                {
                    "track_id": track_id,
                    "attributes": {"color": "blue", "make": "unknown"},
                    "action": "parked",
                    "confidence": 0.8,
                }
            ],
            "ambient": {"light": "night"},
            "visible_text": [],
            "caption": "A blue car is parked in the driveway.",
        }
    )


def _adapter(root: Path, cache: Path | None = None) -> GroqVLMCaptioner:
    return GroqVLMCaptioner(
        api_key="unit-test-key",
        model="qwen/qwen3.8-27b",
        image_root=root,
        cache_dir=cache or root / "cache",
        min_interval_s=0,
    )


def test_vlm_merges_attributes_onto_detector_boxes_and_caches(monkeypatch, tmp_path):
    import perception.groq_vlm as module

    calls = []

    def request(request_obj, **kwargs):
        payload = json.loads(request_obj.data.decode("utf-8"))
        user_content = payload["messages"][1]["content"]
        image_inputs = [item for item in user_content if item["type"] == "image_url"]
        assert len(image_inputs) == 1
        assert payload["response_format"] == {"type": "json_object"}
        calls.append(1)
        return MockResponse(_description())

    monkeypatch.setattr(module, "urlopen", request)
    adapter = _adapter(tmp_path)
    frame = _frame(tmp_path)

    first = adapter.describe_real(frame, [_detection()])
    second_frame = frame.model_copy(update={"frame_id": "F000002"})
    second = adapter.describe_real(second_frame, [_detection()])

    assert first.graph.source == "real_vlm"
    assert first.graph.objects[0].attributes["color"] == "blue"
    assert first.graph.objects[0].bbox == _detection().bbox
    assert first.graph.objects[0].confidence == 0.8
    assert first.api_calls == 1
    assert second.cache_hit
    assert second.api_calls == 0
    assert second.graph.frame_id == "F000002"
    assert len(calls) == 1


def test_vlm_retries_invalid_json_once_then_marks_detector_fallback(monkeypatch, tmp_path):
    import perception.groq_vlm as module

    calls = []

    def request(*args, **kwargs):
        calls.append(1)
        return MockResponse('{"objects": []}')

    monkeypatch.setattr(module, "urlopen", request)
    result = _adapter(tmp_path).describe_real(_frame(tmp_path), [_detection()])

    assert result.vlm_failed
    assert "after one retry" in result.failure_reason
    assert result.api_calls == 2
    assert result.graph.source == "real_detector"
    assert result.graph.objects[0].action == "unknown"
    assert len(calls) == 2


def test_vlm_retries_rate_limit_with_backoff(monkeypatch, tmp_path):
    import perception.groq_vlm as module

    calls = []
    delays = []

    def request(request_obj, timeout):
        calls.append(request_obj)
        if len(calls) == 1:
            raise HTTPError(
                request_obj.full_url,
                429,
                "Rate limited",
                {"Retry-After": "0"},
                BytesIO(b'{"error":{"message":"rate limited"}}'),
            )
        return MockResponse(_description())

    monkeypatch.setattr(module, "urlopen", request)
    monkeypatch.setattr(module.time, "sleep", delays.append)
    result = _adapter(tmp_path).describe_real(_frame(tmp_path), [_detection()])

    assert not result.vlm_failed
    assert result.api_calls == 2
    assert len(calls) == 2
    assert delays == [0.0]


def test_cache_only_vlm_marks_missing_caption_without_network(monkeypatch, tmp_path):
    import perception.groq_vlm as module

    def forbidden_request(*args, **kwargs):
        raise AssertionError("cache-only mode must not contact Groq")

    monkeypatch.setattr(module, "urlopen", forbidden_request)
    adapter = GroqVLMCaptioner(
        api_key="",
        model="qwen/qwen3.8-27b",
        image_root=tmp_path,
        cache_dir=tmp_path / "empty-cache",
        cache_only=True,
    )

    result = adapter.describe_real(_frame(tmp_path), [])

    assert result.skipped_quota
    assert result.api_calls == 0
    assert result.failure_reason == "vlm_skipped_quota"
    assert result.graph.source == "real_detector"


def test_vlm_retries_server_errors_with_exponential_backoff(monkeypatch, tmp_path):
    import perception.groq_vlm as module

    calls = []
    delays = []

    def request(request_obj, timeout):
        calls.append(request_obj)
        if len(calls) < 3:
            raise HTTPError(
                request_obj.full_url,
                503,
                "Unavailable",
                {},
                BytesIO(b'{"error":{"message":"temporarily unavailable"}}'),
            )
        return MockResponse(_description())

    monkeypatch.setattr(module, "urlopen", request)
    monkeypatch.setattr(module.time, "sleep", delays.append)
    result = _adapter(tmp_path).describe_real(_frame(tmp_path), [_detection()])

    assert not result.vlm_failed
    assert result.api_calls == 3
    assert len(calls) == 3
    assert delays == [0.5, 1.0]


def test_vlm_factory_requires_key_and_uses_configured_model(monkeypatch, tmp_path):
    import perception.groq_vlm as module

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("CORVUS_LLM_API_KEY", "")
    monkeypatch.setenv("CORVUS_GROQ_VLM_MODEL", "")
    try:
        GroqVLMCaptioner.from_environment(tmp_path)
    except RuntimeError as error:
        assert "GROQ_API_KEY" in str(error)
    else:
        raise AssertionError("VLM provider accepted missing key")

    monkeypatch.setenv("GROQ_API_KEY", "unit-test-key")
    monkeypatch.setenv("CORVUS_GROQ_VLM_MODEL", "")
    captioner = GroqVLMCaptioner.from_environment(tmp_path)
    assert captioner.model == module._configured_model_id()

    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("CORVUS_LLM_API_KEY", "unit-test-llm-key")
    assert GroqVLMCaptioner.from_environment(tmp_path).api_key == "unit-test-llm-key"

    monkeypatch.setattr(module, "_configured_model_id", lambda: "")
    try:
        GroqVLMCaptioner.from_environment(tmp_path)
    except RuntimeError as error:
        assert "vlm.model_id" in str(error)
    else:
        raise AssertionError("VLM provider accepted missing model configuration")


def test_groq_check_makes_exactly_one_tiny_json_request(monkeypatch, tmp_path):
    import perception.groq_vlm as module

    calls = []

    def request(request_obj, timeout):
        payload = json.loads(request_obj.data.decode("utf-8"))
        user_content = payload["messages"][1]["content"]
        image_inputs = [item for item in user_content if item["type"] == "image_url"]
        assert len(image_inputs) == 1
        image_url = image_inputs[0]["image_url"]["url"]
        assert len(image_url) < 2_000
        with Image.open(BytesIO(base64.b64decode(image_url.split(",", 1)[1]))) as image:
            assert image.size == (32, 32)
        assert request_obj.get_header("User-agent") == "Corvus/0.1"
        calls.append(1)
        return MockResponse('{"ok": true}')

    monkeypatch.setattr(module, "urlopen", request)
    result = _adapter(tmp_path).check_connection()

    assert result == {
        "ok": True,
        "model": "qwen/qwen3.8-27b",
        "api_calls": 1,
        "estimated_tokens": result["estimated_tokens"],
        "latency_ms": result["latency_ms"],
        "wait_time_s": result["wait_time_s"],
    }
    assert result["estimated_tokens"] > 2048
    assert result["latency_ms"] >= 0
    assert result["wait_time_s"] >= 0
    assert len(calls) == 1


def test_vlm_budget_estimate_and_hard_call_cap(monkeypatch, tmp_path):
    import perception.groq_vlm as module

    calls = []

    def request(*args, **kwargs):
        calls.append(1)
        return MockResponse(_description())

    monkeypatch.setattr(module, "urlopen", request)
    adapter = _adapter(tmp_path)
    adapter.max_calls_per_run = 1
    estimate = adapter.estimate_budget(20)
    assert estimate["estimated_calls"] == 1
    assert estimate["estimated_tokens_total"] <= adapter.max_estimated_tokens_per_run

    frame = _frame(tmp_path)
    first = adapter.describe_real(frame, [_detection()])
    second_frame = frame.model_copy(update={"frame_id": "F000002"})

    assert not first.vlm_failed
    second_path = tmp_path / "frames" / "second.jpg"
    Image.new("RGB", (32, 24), color=(100, 110, 120)).save(second_path)
    second_frame = second_frame.model_copy(update={"image": "frames/second.jpg"})
    second = adapter.describe_real(second_frame, [_detection()])
    assert second.vlm_failed
    assert "per-run call cap reached" in second.failure_reason
    assert len(calls) == 1


def test_vlm_rate_limit_wait_uses_retry_after_and_is_reported(monkeypatch, tmp_path):
    import perception.groq_vlm as module

    calls = []
    delays = []

    def request(request_obj, timeout):
        calls.append(request_obj)
        if len(calls) == 1:
            raise HTTPError(
                request_obj.full_url,
                429,
                "Rate limited",
                {"Retry-After": "17"},
                BytesIO(b'{"error":{"code":"rate_limit_exceeded"}}'),
            )
        return MockResponse(_description())

    monkeypatch.setattr(module, "urlopen", request)
    monkeypatch.setattr(module.time, "sleep", delays.append)
    result = _adapter(tmp_path).describe_real(_frame(tmp_path), [_detection()])

    assert not result.vlm_failed
    assert result.api_calls == 2
    assert result.wait_time_s == 17
    assert delays == [17]


def test_vlm_stops_after_one_persistent_rate_limit_retry(monkeypatch, tmp_path):
    import perception.groq_vlm as module

    calls = []
    delays = []

    def request(request_obj, timeout):
        calls.append(request_obj)
        raise HTTPError(
            request_obj.full_url,
            429,
            "Rate limited",
            {"Retry-After": "9"},
            BytesIO(b'{"error":{"code":"rate_limit_exceeded"}}'),
        )

    monkeypatch.setattr(module, "urlopen", request)
    monkeypatch.setattr(module.time, "sleep", delays.append)
    result = _adapter(tmp_path).describe_real(_frame(tmp_path), [_detection()])

    assert result.vlm_failed
    assert result.rate_limited
    assert result.api_calls == 2
    assert delays == [9]


def test_vlm_parses_compound_retry_delay_from_provider_body():
    import perception.groq_vlm as module

    error = HTTPError(
        "https://api.groq.com/openai/v1/chat/completions",
        429,
        "Rate limited",
        {},
        BytesIO(b'{"error":{"message":"Please try again in 16m22.8s."}}'),
    )

    assert module.GroqVLMCaptioner._retry_after_seconds({}, error) == 982.8


def test_cached_only_mode_never_calls_provider(monkeypatch, tmp_path):
    import perception.groq_vlm as module

    def reject_request(*args, **kwargs):
        raise AssertionError("cached-only mode must not call Groq")

    monkeypatch.setattr(module, "urlopen", reject_request)
    adapter = _adapter(tmp_path)
    adapter.cache_only = True

    result = adapter.describe_real(_frame(tmp_path), [_detection()])

    assert result.vlm_failed
    assert result.api_calls == 0
    assert result.skipped_quota
    assert result.failure_reason == "vlm_skipped_quota"


def test_groq_check_reports_redacted_edge_error_details(monkeypatch, tmp_path):
    import perception.groq_vlm as module

    def request(request_obj, timeout):
        raise HTTPError(
            request_obj.full_url,
            403,
            "Forbidden",
            {},
            BytesIO(b"error code: 1010; key=unit-test-key org_private123"),
        )

    monkeypatch.setattr(module, "urlopen", request)
    try:
        _adapter(tmp_path).check_connection()
    except RuntimeError as error:
        message = str(error)
        assert "model=qwen/qwen3.8-27b" in message
        assert "HTTP 403" in message
        assert "error_code=1010" in message
        assert (
            "response_body=error code: 1010; key=[REDACTED] [REDACTED_ORG]"
            in message
        )
        assert "unit-test-key" not in message
        assert "org_private123" not in message
    else:
        raise AssertionError("Groq check unexpectedly accepted an edge error")


def test_invalid_cache_fails_explicitly(monkeypatch, tmp_path):
    import perception.groq_vlm as module

    monkeypatch.setattr(module, "urlopen", lambda *args, **kwargs: MockResponse(_description()))
    adapter = _adapter(tmp_path)
    frame = _frame(tmp_path)
    image_hash = hashlib.sha256(
        (tmp_path / frame.image).read_bytes()
    ).hexdigest()
    cache_path = adapter.cache_dir / f"{adapter.cache_key(image_hash, [_detection()])}.json"
    cache_path.parent.mkdir(parents=True)
    cache_path.write_text("{", encoding="utf-8")

    try:
        adapter.describe_real(frame, [_detection()])
    except RuntimeError as error:
        assert "Invalid VLM cache entry" in str(error)
    else:
        raise AssertionError("corrupt VLM cache was silently ignored")
