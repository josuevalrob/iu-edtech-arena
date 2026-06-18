# Team CUMO — Sprachbrücke 🌉

## Problem
**Amara, 34, fled Ukraine to Germany.** She needs B1 German for residency and
work. The first wall is noun **gender** — der/die/das — and "just memorize it"
fails adults who need to *understand*, in their own language.

## Approach
Sprachbrücke explains gender *why*, in the learner's L1 (Ukrainian). Key choice:
**grammar lives in code, not the model.** The agent never guesses — it calls
`explain_gender`, a deterministic tool ported from a production German app,
returning the real suffix rule or an honest "memorize this one." A hallucinated
rule is worse than none. **Memory** re-surfaces missed words (spaced repetition);
mnemonics are delegated to a **Haiku subagent**, keeping Opus on pedagogy.

## Why it scales
A cheap **Haiku router** picks the model per turn: routine drills stay on Haiku;
only real "explain why" turns spend Opus — so Opus is the exception, not the
default. The ~1,800-token constant context ships once under **prompt caching**.
Swap `LEARNER_L1` for any L1. Cents per learner.

## Ambition
The engine already encodes the full case declension (Nom/Akk/Dat/Gen); we drill
only Nominativ today. Smarter models extend it to *dem* vs *der Mann* with **no
new grammar code** — the deterministic floor holds; the model's ceiling rises.
