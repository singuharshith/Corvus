"""LangGraph tool-loop and local evidence-tool tests."""

import json

from langchain_core.messages import AIMessage, ToolMessage

from agent.graph import CorvusAgent
from agent.citations import validate_citation_references
from agent.langgraph_agent import LangGraphGroqAnswerModel, build_corvus_tools
from agent.tools import CorvusTools
from memory.db import FrameDatabase
from perception.schema import DetectedObject, SceneGraph
from sim.schema import FrameInput


def _database_with_truck() -> FrameDatabase:
    db = FrameDatabase(":memory:")
    db.index_frame(
        frame=FrameInput(
            frame_id="F000001",
            ts="2026-12-01T22:00:00+00:00",
            image="frames/F000001.jpg",
            frame_text="",
            source="real",
        ),
        graph=SceneGraph(
            frame_id="F000001",
            ts="2026-12-01T22:00:00+00:00",
            objects=[
                DetectedObject(
                    local_id="track-1",
                    cls="truck",
                    attributes={"color": "blue"},
                    action="parked",
                    confidence=0.9,
                )
            ],
            ambient={"light": "night"},
            visible_text=[],
            caption="Blue truck parked at the garage.",
            source="real_vlm",
            latency_ms=10,
        ),
        zone="garage",
        provenance="real_vlm",
    )
    return db


class FakeToolCallingModel:
    def __init__(self, citation: str = "F000001") -> None:
        self.tools = []
        self.citation = citation

    def bind_tools(self, tools, **kwargs):
        self.tools = tools
        return self

    def invoke(self, messages):
        if any(isinstance(message, ToolMessage) for message in messages):
            return AIMessage(
                content=f"A blue truck was parked at the garage, {self.citation}."
            )
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_by_object",
                    "args": {"object_class": "truck", "limit": 5},
                    "id": "call-trucks",
                    "type": "tool_call",
                }
            ],
        )


def test_langgraph_calls_local_object_tool_and_returns_citations():
    db = _database_with_truck()
    fake_model = FakeToolCallingModel()
    agent = CorvusAgent(
        CorvusTools(db),
        answer_model=LangGraphGroqAnswerModel(
            api_key="unit-test-key",
            model="qwen/qwen3.8-27b",
            chat_model=fake_model,
        ),
    )

    answer = agent.ask("show all truck events")

    assert answer.citations == ["F000001"]
    assert answer.tool_used == "search_by_object"
    assert "Evidence: F000001" in answer.answer
    assert "search_by_object" in {item.name for item in fake_model.tools}


def test_corvus_tools_offer_bounded_search_summary_and_read_only_action():
    db = _database_with_truck()
    tools = CorvusTools(db)

    rows = tools.search_by_object("truck", zone="garage")
    assert [row.frame_id for row in rows] == ["F000001"]
    assert tools.semantic_search("blue truck")[0].frame_id == "F000001"

    summary = tools.summarize_period(
        "2026-12-01T21:00:00+00:00",
        "2026-12-01T23:00:00+00:00",
    )
    assert summary["frames"] == 1
    assert summary["classes"] == {"truck": 1}

    db.add_alert(
        alert_id="A-LOITER-01",
        alert_type="loitering",
        severity="HIGH",
        zone="main_gate",
        ts="2026-12-01T22:05:00+00:00",
        frame_id="F000001",
        detail="Person observed at the gate.",
    )
    action = tools.propose_drone_action("A-LOITER-01")
    assert not action["executed"]
    assert action["requires_operator_approval"]
    assert tools.get_dossier("A-LOITER-01")["evidence_frame"]["frame_id"] == "F000001"
    assert tools.list_alerts()[0]["alert_id"] == "A-LOITER-01"


def test_fixed_alert_and_clip_summary_tools_return_bounded_cited_evidence():
    db = _database_with_truck()
    db.add_alert(
        alert_id="A-LOITER-01",
        alert_type="loitering",
        severity="HIGH",
        zone="main_gate",
        ts="2026-12-01T22:05:00+00:00",
        frame_id="F000001",
        detail="Person observed at the gate.",
    )
    db.add_alert(
        alert_id="A-RESTRICTED-01",
        alert_type="restricted_person",
        severity="MEDIUM",
        zone="main_gate",
        ts="2026-12-02T00:01:00+00:00",
        frame_id="F000001",
        detail="Person first observed in the restricted main-gate zone.",
    )
    tools = {item.name: item for item in build_corvus_tools(CorvusTools(db))}

    alert_rows = json.loads(tools["alert_context"].invoke({}))
    exact_time_alerts = json.loads(tools["alert_at_00_01"].invoke({}))
    summary = json.loads(tools["clip_summary"].invoke({}))
    truck_events = json.loads(tools["truck_event"].invoke({}))

    assert {row["alert_id"] for row in alert_rows} == {
        "A-LOITER-01",
        "A-RESTRICTED-01",
    }
    assert [row["alert_id"] for row in exact_time_alerts] == ["A-RESTRICTED-01"]
    assert summary["frame_count"] == 1
    assert summary["object_frames_by_class"] == {"truck": 1}
    assert summary["representative_frames"][0]["frame_id"] == "F000001"
    assert truck_events["total_matches"] == 1
    assert truck_events["shown"][0]["frame_id"] == "F000001"


def test_agent_greeting_and_help_do_not_call_answer_model():
    class NoCallModel:
        def answer(self, question, evidence):
            raise AssertionError("greeting/help should not invoke an answer model")

    agent = CorvusAgent(CorvusTools(FrameDatabase(":memory:")), answer_model=NoCallModel())
    assert "Hello" in agent.ask("hi Corvus!").answer
    assert "cannot control a drone" in agent.ask("help").answer


def test_non_evidence_question_gets_help_instead_of_missing_evidence():
    class NoCallModel:
        def answer(self, question, evidence):
            raise AssertionError("non-evidence questions should not search")

    agent = CorvusAgent(CorvusTools(FrameDatabase(":memory:")), answer_model=NoCallModel())

    response = agent.ask("What's the weather today?")

    assert "I can help search recorded property activity" in response.answer
    assert "I don't have evidence" not in response.answer
    assert response.tool_used is None


def test_no_evidence_message_is_reserved_for_evidence_questions():
    agent = CorvusAgent(CorvusTools(FrameDatabase(":memory:")))

    response = agent.ask("Show all truck events")

    assert response.tool_used == "query_frames"
    assert "I don't have any indexed truck evidence" in response.answer


def test_real_clip_scope_excludes_other_track_records():
    db = _database_with_truck()
    frame = FrameInput(
        frame_id="gate:F000002",
        ts="2026-12-01T22:01:00+00:00",
        image="frames/F000002.jpg",
        frame_text="",
        source="real",
    )
    graph = SceneGraph(
        frame_id=frame.frame_id,
        ts=frame.ts,
        objects=[
            DetectedObject(
                local_id="track-2",
                cls="truck",
                attributes={"color": "blue"},
                action="parked",
                confidence=0.9,
                zone="garage",
            )
        ],
        ambient={"light": "night"},
        visible_text=[],
        caption="Blue truck parked at the garage.",
        source="real_vlm",
        latency_ms=10,
    )
    db.index_frame(frame, graph, zone="garage", provenance="real_vlm")

    tools = CorvusTools(db, clip_scope="gate")
    assert [row.frame_id for row in tools.search_by_object("truck")] == ["gate:F000002"]
    assert tools.summarize_period(
        "2026-12-01T21:00:00+00:00",
        "2026-12-01T23:00:00+00:00",
    )["frames"] == 1


def test_langgraph_returns_clip_scoped_citations():
    db = _database_with_truck()
    frame = FrameInput(
        frame_id="gate:F000002",
        ts="2026-12-01T22:01:00+00:00",
        image="frames/F000002.jpg",
        frame_text="",
        source="real",
    )
    graph = SceneGraph(
        frame_id=frame.frame_id,
        ts=frame.ts,
        objects=[
            DetectedObject(
                local_id="track-2",
                cls="truck",
                attributes={"color": "blue"},
                action="parked",
                confidence=0.9,
                zone="garage",
            )
        ],
        ambient={"light": "night"},
        visible_text=[],
        caption="Blue truck parked at the garage.",
        source="real_vlm",
        latency_ms=10,
    )
    db.index_frame(frame, graph, zone="garage", provenance="real_vlm")
    tools = CorvusTools(db, clip_scope="gate")
    model = FakeToolCallingModel(citation="gate:F000002")
    agent = CorvusAgent(
        tools,
        answer_model=LangGraphGroqAnswerModel(
            api_key="unit-test-key",
            model="qwen/qwen3.8-27b",
            chat_model=model,
        ),
    )

    answer = agent.ask("show all truck events")

    assert answer.citations == ["gate:F000002"]
    assert answer.tool_used == "search_by_object"


def test_langgraph_rejects_fabricated_alert_citation():
    db = _database_with_truck()
    model = FakeToolCallingModel(citation="A-FAKE-ALERT")
    agent = CorvusAgent(
        CorvusTools(db),
        answer_model=LangGraphGroqAnswerModel(
            api_key="unit-test-key",
            model="qwen/qwen3.8-27b",
            chat_model=model,
        ),
    )

    try:
        agent.ask("show all truck events")
    except RuntimeError as error:
        assert "citations not present in tool evidence" in str(error)
    else:
        raise AssertionError("fabricated alert citation was accepted")


def test_citation_validator_checks_alert_and_frame_ids():
    answer = (
        "Alert: S02_midnight_loiter:R_RESTRICTED_PERSON:"
        "2026-03-03T23:58:10; frame F000001."
    )
    available = [
        "S02_midnight_loiter:R_RESTRICTED_PERSON:2026-03-03T23:58:10",
        "F000001",
    ]

    assert validate_citation_references(answer, available) == set()
    assert validate_citation_references("Alert A-FAKE-01; frame F000002", available) == {
        "A-FAKE-01",
        "F000002",
    }
    assert validate_citation_references("Blue Ford F150 truck.", available) == set()
    assert validate_citation_references(
        "Frame F000001.", ["scenario:F000001"]
    ) == set()


def test_what_should_i_do_now_uses_latest_alert_evidence():
    db = _database_with_truck()
    db.add_alert(
        alert_id="A-LOITER-01",
        alert_type="loitering",
        severity="HIGH",
        zone="main_gate",
        ts="2026-12-01T22:05:00+00:00",
        frame_id="F000001",
        detail="Person observed during restricted hours.",
    )
    response = CorvusAgent(CorvusTools(db)).ask("what should I do now?")

    assert response.tool_used == "get_dossier"
    assert response.citations == ["A-LOITER-01", "F000001"]
    assert "Review the evidence" in response.answer


def test_agent_answers_objects_and_clip_summary_from_frame_evidence():
    tools = CorvusTools(_database_with_truck())
    agent = CorvusAgent(tools)

    objects = agent.ask("what objects were in the video?")
    summary = agent.ask("give me a one-sentence summary of the clip")

    assert "truck" in objects.answer.lower()
    assert objects.citations == ["F000001"]
    assert "truck" in summary.answer.lower()
    assert summary.citations == ["F000001"]
    assert summary.answer.splitlines()[0].endswith(".")


def test_tool_calling_agent_abstains_when_model_skips_evidence_tools():
    class NoToolModel:
        def bind_tools(self, tools, **kwargs):
            return self

        def invoke(self, messages):
            return AIMessage(content="A person was seen at the gate.")

    agent = CorvusAgent(
        CorvusTools(_database_with_truck()),
        answer_model=LangGraphGroqAnswerModel(
            api_key="unit-test-key",
            model="qwen/qwen3.8-27b",
            chat_model=NoToolModel(),
        ),
    )

    response = agent.ask("what objects were in the video?")

    assert "don't have indexed evidence" in response.answer
    assert response.citations == []
