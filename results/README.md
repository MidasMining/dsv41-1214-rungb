# SojMMLU-30 v1 — rung B results

Run 2026-12-19 against rung B (.60:8323, image v9, seqs=64, spec-3, MOE_V2=1),
thinking pinned off (enable_thinking: false — matching the Anemone comparison
run's no-thinking behavior), temperature 0.0, max_tokens 4096 (runner defaults).

- Strict parse: 28/30 (the 2 misses = `**ANSWER: B**` bold-marker format the v1
  parser doesn't accept — same gotcha the Anemone comparison run hit)
- Lenient re-parse: **30/30** — both strict-misses match the answer key
- Groups: C 5/6+1 parse-miss, M 6/6, L 6/6, S 5/6+1 parse-miss, E 6/6
- Tiers: basic 9/10, applied 9/10, stretch 10/10
- Suite runtime: 43 s total (~1.4 s/question)

Comparison: the Anemone run (no-thinking) = strict 25/30, lenient 30/30 with
the same bold-marker parse pattern. Rung B strict-scores 3 higher on the same
parse rules; lenient ties at 30/30.
