# Corvus Combined Screen Recording

Target runtime: 7 minutes 30 seconds. Use the saved artifacts below; this walkthrough makes no
live Groq calls. Start the dashboard once and leave it open during the recording.

## 00:00–00:50 — Problem and architecture

**On screen:** Show `docs/diagrams/architecture.png`.

**Narration:** A property-monitoring system needs to do more than label individual frames. It needs
to connect observations over time, separate routine activity from events worth reviewing, preserve
the evidence behind an alert, and answer questions without inventing evidence. Corvus is a
prototype for that workflow. Its input can be a synthetic scenario or a licensed clip; frames and
telemetry flow through perception, image-space zones, keyframe selection, entity tracking, rules,
and an evidence index. The alert path adds deduplication and a dossier, and the agent retrieves
evidence from local tools before answering. The architecture diagram shows those boundaries. The
deterministic Track A evaluation is synthetic, so it tests the software logic, not field accuracy.

**Command:**

```powershell
Start-Process docs/diagrams/architecture.png
```

## 00:50–01:50 — Dashboard and index

**On screen:** Open the local dashboard, show its counters, provenance badges, event list, and
search controls. Search the local index and open a frame detail.

**Narration:** The dashboard separates simulated and real provenance. The frame index supports
time, object, zone, and text-oriented retrieval over SQLite and FTS5. A result is useful only when
we can trace it back to a frame. The database is local for this demonstration, and the no-credential
demo builds it from the included simulator history. The dashboard is served only on localhost.

**Commands:**

```powershell
python -m app.cli demo
python -m app.web
```

## 01:50–02:40 — Simulated incident and dossier

**On screen:** Show the S02 restricted-person dossier and its cited evidence frame.

**Narration:** This is a simulated incident, not a real intrusion. At 00:01, a person is first
observed in the restricted `main_gate` zone. The dossier records the alert type, zone, justification,
and evidence frame `S02_midnight_loiter:F000018`. The alert is inspectable rather than a bare
notification. A separate loitering dossier records the 300-second dwell at 00:06. The two artifacts
show the distinction between first-observation and dwell alerts.

**Commands:**

```powershell
Get-Content results/dossiers/S02_midnight_loiter/S02_midnight_loiter_R_RESTRICTED_PERSON_2026-03-04T00_01_00.json
Get-Content results/dossiers/S02_midnight_loiter/S02_midnight_loiter_loitering_2026-03-04T00_06_00.json
```

## 02:40–04:00 — Agent questions and citations

**On screen:** Show the saved transcript records and their citation-validation badges.

**Narration:** The agent uses retrieval tools over the simulated database. First, “show all truck
events” returns a sample of eight frames out of 432 matches, so it explicitly does not claim to show
every row. Second, “what objects were in the video?” summarizes person, car, truck, van, and animal
classes with representative frame citations. Third, “why did you alert at 00:01?” points to the
restricted main-gate observation and cites both the alert ID and `S02_midnight_loiter:F000018`.
The saved run validated citations against SQLite. These are answers about the simulated/indexed
database, not the park clip.

**Command (prints only the three saved, citation-validated interactions; it does not call Groq):**

```powershell
python -c "import json; d=json.load(open('results/agent_transcripts/transcripts.json', encoding='utf-8')); [print(x['question'] + '\n' + x['answer'] + '\nEvidence: ' + ', '.join(x['citations'])) for x in d['interactions'] if x['question'] in {'show all truck events', 'what objects were in the video?', 'why did you alert at 00:01'}]"
```

## 04:00–05:00 — Park-clip negative control

**On screen:** Show the contact sheet, zone overlay, and dashboard's saved final frame. State that the
image labels are assumed time, not camera time.

**Narration:** This is one open-licensed Internet Archive park clip, visibly a lawn and path rather
than a residence. It is an empty-scene negative control. The local detector, tracker, and zones
processed all 14 sampled frames: zero tracks and zero alerts. The earlier successful Groq answer
covered one frame; the free-tier daily limit left the other 13 detector-only. The cache-only
continuation made zero provider calls. Wall-clock time is assumed and telemetry is simulated.

**Commands (inspect the completed run and open its review images; no replay or VLM call):**

```powershell
python -m app.cli clips check
python -c "import json; s=json.load(open('data/real/live/state.json', encoding='utf-8')); print({k:s.get(k) for k in ('frames_processed','keyframes','entities_tracked','vlm_captioned_frames','vlm_skipped_quota_frames','alerts_fired')})"
Start-Process results/clip_review/open_betts_park_anerley_videos_3_contact.jpg
Start-Process results/clip_review/open_betts_park_anerley_videos_3_zones.jpg
```

## 05:00–06:05 — Scale charts

**On screen:** Show `scale_size.png`, `scale_latency.png`, then `scale_context.png`.

**Narration:** These charts are from the synthetic scale benchmark. At 200,000 frames, the gated
index measured 77,642,094 bytes and the ungated index 92,129,905 bytes. Gated semantic-query
latency had a measured p50 of 157.144 milliseconds, compared with 1,127.545 milliseconds ungated.
These are measurements from this machine and benchmark, not production-service guarantees.

**Commands:**

```powershell
Start-Process results/scale_size.png
Start-Process results/scale_latency.png
Start-Process results/scale_context.png
```

## 06:05–07:30 — Failures, limits, and close

**On screen:** Show the cached VLM evaluation and red-team report, then return to the limitations
slide.

**Narration:** The real VLM did not recognize the schematic top-down renders: the cached evaluation
measured zero object recall, and the captions described layouts and markers instead. That is a
documented out-of-distribution limitation, not a result to hide or tune away. The real park replay
is also not a residential test: only one of 14 frames has a Groq caption because of the free-tier
quota. Track A is synthetic with ground truth; the park footage is a single open-licensed negative
control; the clock is assumed; and telemetry is simulated. These results do not generalize to a
real deployment. The next steps are photorealistic evaluation data, real telemetry, careful
privacy and licensing review, and more VLM capacity or a local fallback. Corvus is a prototype for
evidence-grounded review, not an autonomous security decision-maker.

**Commands:**

```powershell
Get-Content results/vlm_on_rendered.md
Get-Content results/redteam.md
```
