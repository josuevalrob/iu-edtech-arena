# Team CUMO — Sprachbrücke 🌉

## Problem
**Amara, 34, fled Ukraine to Germany.** She needs B1 German for her residency
and a job. The first wall every German learner hits is noun **gender** —
der/die/das — and the standard advice, "just memorize it," fails adults who
need to *understand*, fast, in their own language. A tutor that hallucinates a
grammar rule is worse than none.

## Approach
Sprachbrücke teaches gender by explaining *why*, in the learner's L1 (Ukrainian).
The key design choice: **grammar lives in code, not the model.** The agent never
guesses a rule — it calls `explain_gender`, a deterministic tool ported from a
production German app, which returns the real suffix/prefix rule or an honest
"memorize this one." The model does empathy and translation; code guarantees
correctness. **Memory** tracks missed words and re-surfaces them (spaced
repetition); mastery = getting a previously-missed word right. Mnemonics are
delegated to a **Haiku subagent**, keeping Opus on pedagogy.

## Why it scales
Opus reasons; **Haiku** does high-volume mnemonics. The system prompt + word
bank ship once under **prompt caching**, so a 50-turn session pays for them
once. One prompt, any native language — swap `LEARNER_L1` and the same tutor
serves Arabic, Dari, or Tigrinya speakers. Cents per learner, millions of
learners.
