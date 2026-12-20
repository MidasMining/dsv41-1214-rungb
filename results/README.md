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

## V2 + V3 (same run session)

- **V2**: strict 23/30 (7 bold-marker parse misses), **lenient 30/30** — all 7
  recovered answers match the key. (Anemone: strict 22/30, lenient 30/30.)
- **V3**: 26/30 answered (4 parse-misses, all lenient-recoverable; NO 32k-token
  run-ons on our config), unscored — the V3 grading key is private.
  (Anemone: 28/30 answered, 2 hit the 32,768-token limit.)
- Thinking pinned off on all runs (enable_thinking: false).

## Thinking-on runs (Sojun's protocol: thinking on, 64k generation budget)

Re-run 2026-12-19 with `enable_thinking: true` + `--max-tokens 65536` (the
bench author's instruction), same endpoint/config:

- **V1: 30/30 strict, 0 errors** (36.98 s)
- **V2: 30/30 strict, 0 errors** — moderate/hard/challenge all 10/10 (58.69 s)
- **V3: 30/30 answered, 0 parse errors, NO 32k-token run-ons** (138.29 s;
  unscored — the V3 grading key is private). Reasoning chains: median ~366,
  max 4,383 tokens (thinking engaged and completing within budget).

vs the Anemone comparison run (no-thinking): V1 strict 25/30, V2 strict
22/30, V3 28/30 answered with two 32k-token run-ons. With thinking on, rung B
scores perfect on both scoreable versions and completes every V3 item within
budget — no truncations, no parse misses.

## V3 GRADED (real key provided by Sojun 2026-12-19): **30/30** — C 6/6, M 6/6,
L 6/6, S 6/6, E 6/6; technical 18/18, general 12/12. Zero misses.

**Thinking-on totals across V1+V2+V3: 90/90.**
