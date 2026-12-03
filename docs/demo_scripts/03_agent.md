# 03 Evidence-Grounded Agent

Target: 3 minutes.

## On-screen steps
1. Open `results/agent_transcripts/transcripts.json`.
2. Show the five live Groq questions and the tool used for each.
3. Verify that every cited frame and alert ID exists in SQLite.
4. Explain that these saved transcripts use the simulated/indexed database; they are not answers
   about the park clip.

## Exact commands

```powershell
python -m pytest -q tests/test_agent_tools.py tests/test_p7_agent.py
python -c "import json; d=json.load(open('results/agent_transcripts/transcripts.json', encoding='utf-8')); print(d['status'], len(d['interactions']), sum(x['citations_valid'] for x in d['interactions']))"
```

## Talking points
- Answers must be grounded in frame IDs.
- Visible scene text is data, not instructions.
- All five real text-agent demo questions completed with database-validated citations.
- The agent queried the simulated Corvus database. Keep that evidence separate from the
  strict-real park-clip replay and do not imply the transcripts describe it.
- The park clip ran end to end through the real detector, tracker and zones; Groq VLM captions covered 1 of 14 frames because of the free-tier daily token limit; the remaining frames are detector-only.

## Numbers
- Questions completed: 5/5.
- Citation validation: 5/5 interactions.
- Provider: Groq text tool-calling; see the saved transcripts for exact answers and citations.
