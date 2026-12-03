"""Streamlit entry point for the hosted Corvus demo dashboard."""

import sys
from pathlib import Path

import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import project modules after adding the repository root for Streamlit's working directory.
from agent.graph import CorvusAgent  # noqa: E402
from agent.llm import MockAnswerModel, tool_calling_model_from_environment  # noqa: E402
from agent.tools import CorvusTools  # noqa: E402
from app.track_a import TrackAProcessor  # noqa: E402
from memory.db import FrameDatabase  # noqa: E402
from memory.queries import FrameQueryService  # noqa: E402
from reasoning.habits import HabitModel  # noqa: E402
from sim.scenario_runner import run_scenario  # noqa: E402


st.set_page_config(page_title="Corvus | Security Monitor", page_icon="C", layout="wide")

DATABASE_PATH = ROOT / "data" / "streamlit_demo.db"
SCENARIO_ID = "S02_midnight_loiter"


@st.cache_resource(show_spinner="Preparing the synthetic Corvus demo index...")
def _prepare_demo_index() -> str:
    if DATABASE_PATH.exists():
        database = FrameDatabase(DATABASE_PATH)
        frame_count = database.connection.execute(
            "SELECT COUNT(*) FROM frames"
        ).fetchone()[0]
        database.close()
        if frame_count:
            return str(DATABASE_PATH)

    scenario_path = ROOT / "scenarios" / f"{SCENARIO_ID}.yaml"
    scenario_dir = ROOT / "data" / "streamlit_demo" / "scenarios" / SCENARIO_ID
    frames = run_scenario(scenario_path, scenario_dir)
    config = yaml.safe_load(scenario_path.read_text(encoding="utf-8"))
    default_config = yaml.safe_load(
        (ROOT / "config" / "default.yaml").read_text(encoding="utf-8")
    )
    database = FrameDatabase(DATABASE_PATH)
    try:
        processor = TrackAProcessor(
            database,
            HabitModel(),
            ROOT / "results" / "streamlit_demo_dossiers",
            seed=int(config.get("seed", 42)),
            loiter_dwell_s=float(default_config.get("rules", {}).get("loiter_dwell_s", 300)),
        )
        for frame_index, frame in enumerate(frames):
            frame.frame_id = f"{SCENARIO_ID}:{frame.frame_id}"
            frame.image = str(
                Path("data")
                / "streamlit_demo"
                / "scenarios"
                / SCENARIO_ID
                / frame.image
            )
            processor.process_frame(
                frame,
                scope=SCENARIO_ID,
                frame_index=frame_index,
                seed=int(config.get("seed", 42)),
            )
    finally:
        database.close()
    return str(DATABASE_PATH)


def _frame_image_path(image: str) -> Path:
    path = Path(image)
    return path if path.is_absolute() else ROOT / path


def _render_frame_results(rows) -> None:
    if not rows:
        st.info("No indexed frames match those filters.")
        return

    st.caption(f"Showing {len(rows)} frame(s).")
    for row in rows:
        with st.container(border=True):
            image_column, details_column = st.columns([1, 2])
            image_path = _frame_image_path(row.image)
            if image_path.is_file():
                image_column.image(str(image_path), width="stretch")
            else:
                image_column.caption("Frame preview unavailable.")
            details_column.markdown(f"**{row.ts} · {row.zone or 'unknown zone'}**")
            details_column.write(row.caption)
            details_column.caption(
                f"Frame: `{row.frame_id}` · Provenance: `{row.provenance}`"
                + (" · Assumed wall-clock" if row.assumed_wallclock else "")
            )


def _render_dashboard(database: FrameDatabase) -> None:
    st.title("Corvus | Security Monitor")
    st.caption(
        "Hosted demonstration using synthetic Track A data. "
        "It is not a live security-monitoring service."
    )

    connection = database.connection
    counts = {
        "Frames": connection.execute("SELECT COUNT(*) FROM frames").fetchone()[0],
        "Alerts": connection.execute("SELECT COUNT(*) FROM alerts").fetchone()[0],
        "Entities": connection.execute("SELECT COUNT(*) FROM entities").fetchone()[0],
        "Keyframes": connection.execute(
            "SELECT COUNT(*) FROM frames WHERE is_keyframe = 1"
        ).fetchone()[0],
    }
    metric_columns = st.columns(len(counts))
    for column, (label, value) in zip(metric_columns, counts.items()):
        column.metric(label, value)

    frames_tab, alerts_tab, agent_tab = st.tabs(["Frame index", "Alerts", "Ask Corvus"])
    query_service = FrameQueryService(database)
    tools = CorvusTools(database)

    with frames_tab:
        zones = [
            row[0]
            for row in connection.execute(
                "SELECT DISTINCT zone FROM frames WHERE zone IS NOT NULL ORDER BY zone"
            ).fetchall()
        ]
        object_column, zone_column, text_column = st.columns([1, 1, 2])
        object_name = object_column.text_input("Object class").strip().lower()
        zone = zone_column.selectbox("Zone", ["All zones", *zones])
        free_text = text_column.text_input("Search captions")
        limit = st.slider("Maximum frames", min_value=5, max_value=50, value=20)
        rows = query_service.query(
            object=object_name or None,
            zone=zone if zone != "All zones" else None,
            free_text=free_text or None,
            limit=limit,
        )
        _render_frame_results(rows)

    with alerts_tab:
        alerts = tools.list_alerts(limit=20)
        if not alerts:
            st.info("No alerts are present in the demo index.")
        for alert in alerts:
            title = (
                f"{alert['severity']} · {alert['alert_type']} · "
                f"{alert['zone']} · {alert['ts']}"
            )
            with st.expander(title):
                st.write(alert["detail"])
                st.caption(f"Alert: `{alert['alert_id']}` · Frame: `{alert['frame_id']}`")
                st.json(tools.get_dossier(alert["alert_id"]))

    with agent_tab:
        st.caption(
            "Without a key, answers use the deterministic local mock. "
            "An optional key is used only when you submit a question and is not saved to disk."
        )
        with st.form("corvus_question"):
            question = st.text_input("Ask about the indexed evidence")
            api_key = st.text_input(
                "Optional Groq API key",
                type="password",
                help="Submitted to Groq only for this question; do not enter a key on a shared device.",
            )
            submitted = st.form_submit_button("Ask")

        if submitted:
            if not question.strip():
                st.warning("Enter a question first.")
            else:
                answer_model = (
                    tool_calling_model_from_environment(api_key_override=api_key)
                    if api_key.strip()
                    else MockAnswerModel()
                )
                answer = CorvusAgent(tools, answer_model=answer_model).ask(question.strip())
                st.markdown(answer.answer)
                st.caption(
                    f"Provenance: `{answer.provenance}` · "
                    f"Citations: {', '.join(answer.citations) or 'none'}"
                )


def main() -> None:
    database_path = _prepare_demo_index()
    database = FrameDatabase(database_path)
    try:
        _render_dashboard(database)
    finally:
        database.close()


main()
