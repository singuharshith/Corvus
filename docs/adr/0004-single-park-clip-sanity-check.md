# ADR 0004: Single park clip as a real-video sanity check

## Status

Accepted — user decision under time constraint.

## Decision

Use the existing open-licensed `open_betts_park_anerley_videos_3` clip as the only real
video sanity check. Describe its visible content honestly as a park lawn and path, not a
residential scene. Do not search for or fetch additional stock footage.

## Consequences

- The user confirmed the ground-truth note and `yard_zone`; the manifest and zone file record that
  status.
- `clips check` passes. The Groq vision check later passed after a 17-second provider wait,
  using two API attempts and 486.6 ms on the successful call. Strict-real uses the configured
  15-call/40,000-estimated-token run guard and keyframes only.
- A later strict-real attempt processed 10 of 14 sampled frames and was manually stopped after no
  progress under quota pressure. It recorded 2 VLM invocations (one successful), 0 tracks, 0 alerts,
  954 seconds waiting, and 422.95 ms successful-call median latency. This is partial evidence only.
- This single clip does not establish residential monitoring performance or generalize to
  deployments.
