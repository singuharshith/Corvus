.PHONY: setup fixtures demo test eval clean

setup:
	python -m pip install -r requirements.txt

fixtures:
	python -m sim.generate_fixtures

demo:
	python -m sim.generate_fixtures
	python -m app.cli query --object truck --limit 5
	python -m memory.demo_s10
	python -m reasoning.scenario_run
	python -m agent.demo

test:
	python -m pytest -q
	python -m ruff check .

eval:
	python -m eval.run_p8
