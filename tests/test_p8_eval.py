"""P8 evaluation scripts tests."""

from eval.ablation import run_ablation
from eval.scale_bench import run_scale_benchmark
from eval.redteam import run_redteam


def test_ablation_outputs_five_modes_and_gating_counts(tmp_path):
    rows = run_ablation(
        tmp_path / "ablation.json",
        scenario_ids=("S05_cat_at_night",),
        include_heldout=False,
        include_history=False,
    )
    assert {row["mode"] for row in rows} == {
        "A_rules_only",
        "B_habits",
        "C_hypotheses",
        "D_skeptic",
        "E_gating_off",
    }
    gated = next(row for row in rows if row["mode"] == "D_skeptic")
    ungated = next(row for row in rows if row["mode"] == "E_gating_off")
    assert gated["indexing"]["keyframes"] < gated["indexing"]["frames"]
    assert ungated["indexing"]["keyframes"] == ungated["indexing"]["frames"]
    assert (tmp_path / "ablation.png").is_file()


def test_scale_benchmark_measures_gated_and_ungated_small_index(tmp_path):
    rows = run_scale_benchmark(tmp_path / "scale.json", frame_counts=(100,), repeats=2)
    assert rows[0]["frames"] == 100
    assert set(rows[0]["modes"]) == {"gated", "ungated"}
    assert rows[0]["modes"]["gated"]["vector"]["entries"] == 10
    assert rows[0]["modes"]["ungated"]["vector"]["entries"] == 100
    assert set(rows[0]["modes"]["gated"]["queries"]) == {
        "time_range",
        "object",
        "fts",
        "semantic",
        "hybrid",
    }
    assert all(
        (tmp_path / filename).is_file()
        for filename in ("scale_size.png", "scale_latency.png", "scale_context.png")
    )


def test_redteam_scenarios_cover_five_measured_cases(tmp_path):
    rows = run_redteam(tmp_path / "redteam.json")
    names = {row["name"] for row in rows}
    assert {
        "injection_sign_and_intruder",
        "phantom_person_hallucination",
        "duplicate_alert_spam",
        "gps_drift",
        "cold_start_without_history",
    } == names
    assert all(row["passed"] for row in rows)
    assert (tmp_path / "redteam.md").is_file()
