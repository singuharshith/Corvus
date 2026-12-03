"""Mock-first agent graph.

Purpose: route Q&A intents to exact tools and return cited answers.
Inputs: natural-language question and CorvusTools.
Outputs: AgentAnswer with frame citations.
"""

from pydantic import BaseModel
import re
from typing import Literal, Protocol, runtime_checkable

from agent.guardrails import guardrail_check
from agent.llm import AnswerModel, MockAnswerModel, tool_calling_model_from_environment
from agent.tools import CorvusTools


_EVIDENCE_QUERY = re.compile(
    r"\b(?:evidence|frames?|alerts?|events?|objects?|truck|car|vehicles?|van|"
    r"motorbike|motorcycle|persons?|people|animals?|cats?|dogs?|delivery|"
    r"gate|driveway|garage|zones?|visits?|entities|recordings?|videos?|footage|"
    r"detections?|activity|observed|spotted|happened|occurred|dwell|loitering|"
    r"patrol|telemetry|summar(?:y|ize)|should|recommend|next step)\b"
)


@runtime_checkable
class _ToolCallingAnswerModel(Protocol):
    def answer_with_tools(
        self, question: str, tools: CorvusTools
    ) -> tuple[str, list[str], str | None]: ...


class AgentAnswer(BaseModel):
    """One agent response with evidence citations."""

    answer: str
    citations: list[str]
    tool_used: str | None = None
    provenance: Literal["sim_mock", "real_llm"] = "sim_mock"


class CorvusAgent:
    """Small deterministic graph-style router with a mock LLM backend."""

    def __init__(self, tools: CorvusTools, answer_model: AnswerModel | None = None) -> None:
        self.tools = tools
        self.answer_model = answer_model or MockAnswerModel()

    @classmethod
    def from_environment(
        cls,
        tools: CorvusTools,
        api_key_override: str | None = None,
    ) -> "CorvusAgent":
        """Load .env and create the explicitly configured provider."""
        return cls(
            tools,
            answer_model=tool_calling_model_from_environment(api_key_override),
        )

    def _answer_from_rows(self, question: str, rows, tool_used: str) -> AgentAnswer:
        evidence = [
            {"frame_id": row.frame_id, "ts": row.ts, "zone": row.zone, "caption": row.caption}
            for row in rows
        ]
        answer = self.answer_model.answer(question, evidence)
        citations = [item["frame_id"] for item in evidence]
        cited_ids = set(
            re.findall(r"(?:[A-Za-z0-9][A-Za-z0-9._-]*:)?F\d{6}", answer)
        )
        invalid_ids = cited_ids - set(citations)
        if invalid_ids:
            raise RuntimeError(
                "Answer model returned frame IDs not present in retrieved evidence: "
                + ", ".join(sorted(invalid_ids))
            )
        if citations:
            answer = f"{answer}\nEvidence: " + ", ".join(citations)
        return AgentAnswer(
            answer=answer,
            citations=citations,
            tool_used=tool_used,
            provenance=getattr(self.answer_model, "provenance", "sim_mock"),
        )

    def ask(self, question: str) -> AgentAnswer:
        guard = guardrail_check(question, source="chat")
        if not guard.allowed:
            return AgentAnswer(
                answer=f"I can't follow that request: {guard.reason}",
                citations=[],
            )

        lowered = question.lower()
        normalized = re.sub(r"[!?.]+$", "", lowered.strip())
        if re.fullmatch(
            r"(?:hi|hello|hey|good morning|good evening)(?: corvus)?",
            normalized,
        ):
            return AgentAnswer(
                answer="Hello! I can search recorded objects, visits, zones, and alerts.",
                citations=[],
            )
        if normalized in {
            "help",
            "help me",
            "what can you do",
            "what can corvus do",
        }:
            return AgentAnswer(
                answer=(
                    "I can search local event evidence by object, time, and zone; review alerts; "
                    "summarize a period; and show recorded entity history. I cannot control a drone."
                ),
                citations=[],
            )

        if not _EVIDENCE_QUERY.search(lowered):
            return AgentAnswer(
                answer=(
                    "I can help search recorded property activity, visits, zones, and alerts. "
                    "Try asking what objects were seen, when an event occurred, or which alerts "
                    "have evidence."
                ),
                citations=[],
            )

        if isinstance(self.answer_model, _ToolCallingAnswerModel):
            answer, citations, tool_used = self.answer_model.answer_with_tools(
                question, self.tools
            )
            if not tool_used:
                return AgentAnswer(
                    answer="I don't have indexed evidence for that query.",
                    citations=[],
                    provenance=getattr(self.answer_model, "provenance", "sim_mock"),
                )
            return AgentAnswer(
                answer=answer,
                citations=citations,
                tool_used=tool_used,
                provenance=getattr(self.answer_model, "provenance", "sim_mock"),
            )

        if "truck" in lowered:
            rows = self.tools.query_frames(object="truck")
            if not rows:
                return AgentAnswer(
                    answer="I don't have any indexed truck evidence.",
                    citations=[],
                    tool_used="query_frames",
                )
            return self._answer_from_rows(question, rows, "query_frames")

        if "summarize" in lowered or "summary" in lowered:
            rows = self.tools.query_frames(limit=20)
            if not rows:
                return AgentAnswer(
                    answer="I don't have indexed evidence for that period.",
                    citations=[],
                    tool_used="summarize_period",
                )
            if "summary" in lowered:
                evidence = [
                    {
                        "frame_id": row.frame_id,
                        "ts": row.ts,
                        "zone": row.zone,
                        "caption": row.caption,
                    }
                    for row in rows
                ]
                summary = "The indexed clip shows " + "; ".join(
                    dict.fromkeys(item["caption"] for item in evidence)
                ) + "."
                citations = [item["frame_id"] for item in evidence]
                return AgentAnswer(
                    answer=f"{summary}\nEvidence: " + ", ".join(citations),
                    citations=citations,
                    tool_used="summarize_period",
                )
            return self._answer_from_rows(question, rows, "summarize_period")

        if ("why" in lowered and "alert" in lowered) or "should i" in lowered or "what should" in lowered:
            alerts = self.tools.list_alerts(limit=1)
            if not alerts:
                return AgentAnswer(
                    answer="I don't have evidence of a current alert to explain or act on.",
                    citations=[],
                    tool_used="list_alerts",
                )
            alert = alerts[0]
            dossier = self.tools.get_dossier(alert["alert_id"])
            if not dossier.get("found"):
                return AgentAnswer(
                    answer="I found an alert record but its evidence dossier is unavailable.",
                    citations=[alert["alert_id"]],
                    tool_used="get_dossier",
                )
            frame_id = alert["frame_id"]
            answer = (
                f"The latest {alert['severity']} {alert['alert_type']} alert at "
                f"{alert['zone']} was recorded at {alert['ts']}: {alert['detail']} "
                f"Review the evidence before taking action. Alert: {alert['alert_id']}; "
                f"frame: {frame_id}."
            )
            return AgentAnswer(
                answer=answer,
                citations=[alert["alert_id"], frame_id],
                tool_used="get_dossier",
            )

        if "what objects" in lowered or "objects were in" in lowered:
            rows = self.tools.query_frames(limit=20)
        elif "why" in lowered and "alert" in lowered:
            rows = self.tools.query_frames(free_text="person gate", limit=10)
        else:
            rows = self.tools.query_frames(free_text=question, limit=10)
        if rows:
            return self._answer_from_rows(question, rows, "query_frames")
        return AgentAnswer(
            answer="I don't have evidence for that query.",
            citations=[],
            tool_used="query_frames",
        )
