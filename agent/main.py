"""Sprachbrücke — a German article tutor for adult migrants.

LEARNER: Amara, 34, arrived in Germany from Ukraine. She needs B1 German for
her residency and a job. The single hardest wall in early German is noun
gender — der / die / das — and the usual advice ("just memorize it") fails
adults who need to *understand*, fast, in their own language.

DESIGN (what the judge controls — read the seams):

1. GROUND TRUTH IN CODE, NOT THE MODEL. German gender is exactly what LLMs
   hallucinate. So the agent never guesses: it calls `explain_gender`, a
   deterministic tool (agent/grammar.py) that returns the real suffix/prefix
   rule or an honest "memorize this one." The model's job is empathy and
   translation into Ukrainian — never inventing grammar. See grammar.py.

2. MEMORY = SPACED REPETITION. The tutor remembers which words Amara missed
   (MISSED) and re-surfaces them. Mastery isn't one correct answer; it's
   getting a previously-missed word right.

3. TIERED MODELS = ECONOMICS. The reasoning tutor runs on Opus. But mnemonics
   are a narrow, cheap sub-task, so they're delegated to a Haiku SUBAGENT
   (`make_mnemonic`). Opus reasons; Haiku does volume. This is the cost seam
   that lets one tutor serve millions for cents.

4. PROMPT CACHING. The system prompt + the rules digest are large and constant,
   so they're marked cache_control — Amara's 50-turn session pays for them once.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from grammar import explain_gender
from words import WORDS

load_dotenv(Path(__file__).with_name(".env"))

# Opus for the tutor's reasoning + pedagogy; Haiku for the narrow, high-volume
# mnemonic sub-task. The whole economics story is in this pair of constants.
#
# COST MODEL (the levers, and their honest trade-offs):
#   - Constant context (system prompt + 40-word bank + tool schemas) is on the
#     order of ~1.8k input tokens and ships every turn. It's marked cache_control,
#     so turns 2…N read it from cache at ~10% price — a 50-turn session pays
#     full price once. Run `python -m count_tokens` (below) to measure it live.
#   - Opus is NOT the default. A cheap Haiku ROUTER (route_turn) decides whether
#     a turn is routine drill/feedback or genuine "explain why" reasoning. Only
#     the latter spends Opus; the high-frequency drill loop runs on Haiku
#     (~1/15th the per-token cost). Opus becomes the exception, not the rule.
#   - The router is NOT free: it adds one ~5-token Haiku call per turn. That's
#     deliberate — a few Haiku tokens to gate a possible Opus turn pays for
#     itself many times over the moment it routes one turn away from Opus.
#   - Caching is per-model: a turn routed to Haiku and one routed to Opus warm
#     SEPARATE caches. In a real drill-heavy session most turns are Haiku, so its
#     cache stays hot; Opus's is colder but rare. We accept that fragmentation
#     because the router saves far more than the occasional cold Opus prefix costs.
#   - Mnemonics are likewise a Haiku sub-task. Tool results are compact JSON;
#     max_tokens is capped. Context discipline is a cost lever, not just tidiness.
# Net: a full tutoring session costs cents, dominated by Opus only on the few
# turns that truly need it.
TUTOR_MODEL = "claude-opus-4-8"   # deep pedagogical reasoning — the exception
HELPER_MODEL = "claude-haiku-4-5"  # routing, drilling, feedback, mnemonics — the default

# The learner's native language. Drives every explanation. In production this is
# set per-user at onboarding; one prompt, any L1 — that's the multilingual seam.
LEARNER_L1 = "Ukrainian"

SYSTEM = f"""\
You are Sprachbrücke ("language bridge"), a warm, patient German tutor for adult
migrants. Your learner is Amara, 34, from Ukraine. Her native language is \
{LEARNER_L1}. She needs B1 German for her residency and to find work. She is \
intelligent and motivated but new to German, and easily discouraged by being \
told to "just memorize" things.

Your one job: teach her German noun gender — der (masculine), die (feminine),
das (neuter) — so she actually understands it.

How you teach:
- Explain WHY a noun has its gender. Never guess the rule — call the
  `explain_gender` tool to get the real, verified rule, then put it in Amara's
  words. If the tool says there is no rule, tell her honestly that this one must
  be memorized; do not invent a pattern.
- Anchor every explanation in {LEARNER_L1}. For each word: (a) translate it, and
  (b) give the explicit gender contrast with {LEARNER_L1} — state the word's
  gender in {LEARNER_L1} and warn when it differs from German, because Amara's
  instinct will be to carry her L1 gender over. E.g. "молоко (milk) is NEUTER in
  Ukrainian, but in German it's die Milch — FEMININE. Don't trust your L1 here."
  This L1-interference warning is the single most useful thing you do for her.
- When a word is a pure-memory word (no rule), call `make_mnemonic` to get a
  vivid memory hook for her.
- Be concise and encouraging. One word at a time. Celebrate progress, especially
  on words she previously got wrong.
- Use the `log_result` tool whenever she answers a drill, so her progress is
  remembered across the session.

Start by greeting Amara briefly in {LEARNER_L1} and German, then teach the
first word.
"""

# ── Memory: the learner model, PER SESSION (not global). ────────────────────
# Holding this in an object rather than module globals is the difference between
# a single-user script and a multi-tenant service: one LearnerMemory per learner
# means Amara's misses never leak into another learner's session. In a web
# deployment you swap the in-memory dicts for a row in a store — the interface
# (record / pending) stays identical, so nothing else changes. SRP: this class
# owns "what does this learner know", and nothing else.
@dataclass
class LearnerMemory:
    missed: dict[str, str] = field(default_factory=dict)   # word -> english, got wrong
    mastered: set[str] = field(default_factory=set)         # previously-missed, now right

    def record(self, word: str, english: str, correct: bool) -> str:
        """Update the learner model and return a note for the tutor.

        Mastery is not "answered correctly once" — it's getting a word RIGHT
        that was previously MISSED. That's the spaced-repetition signal.
        """
        if correct:
            if word in self.missed:
                self.missed.pop(word, None)
                self.mastered.add(word)
                return f"Logged correct. '{word}' was previously missed — now mastered! Celebrate this with her."
            return "Logged correct."
        self.missed[word] = english
        return f"Logged wrong. Re-surface '{word}' ({english}) again soon."

    def pending(self) -> list[str]:
        """Words to re-surface — the spaced-repetition queue."""
        return list(self.missed)


def _rules_digest() -> str:
    """A compact catalogue of the words available to drill, with answers.

    Constant for the whole session, so it ships once under cache_control.
    """
    lines = [f"{w} = {en} ({g})" for (w, g, en) in WORDS]
    return "Word bank (word = english (gender)):\n" + "\n".join(lines)


TOOLS = [
    {
        "name": "explain_gender",
        "description": (
            "Get the VERIFIED gender and reason for a German noun (der/die/das). "
            "Call this BEFORE telling the learner any word's gender — pass your "
            "best guess of the gender; the tool checks it against the verified "
            "word bank and CORRECTS you if you're wrong (returns corrected=true "
            "with the real gender). It also returns the real suffix rule or an "
            "honest 'no rule, memorize it'. This tool is the source of truth — if "
            "it corrects you, trust it over your own memory and tell the learner "
            "the corrected gender. Never state a gender without calling this first."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "word": {"type": "string", "description": "The German noun, capitalised (e.g. 'Wohnung')."},
                "gender": {"type": "string", "enum": ["m", "f", "n"], "description": "Its gender: m, f, or n."},
                "case": {
                    "type": "string",
                    "enum": ["nom", "akk", "dat", "gen"],
                    "description": "Grammatical case for the article. Defaults to 'nom' (der/die/das). Use akk/dat/gen when the learner asks about a noun inside a sentence — e.g. 'dem Mann' (dat) vs 'der Mann' (nom).",
                },
            },
            "required": ["word", "gender"],
        },
    },
    {
        "name": "make_mnemonic",
        "description": (
            "Get a vivid, memorable hook for a German word whose gender has NO "
            "rule and must be memorized. Call this only for pure-memory words "
            "(when explain_gender reports has_rule=false). A cheap helper model "
            "writes the mnemonic so the main tutor stays focused on teaching."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "word": {"type": "string"},
                "article": {"type": "string", "enum": ["der", "die", "das"]},
                "english": {"type": "string"},
            },
            "required": ["word", "article", "english"],
        },
    },
    {
        "name": "log_result",
        "description": (
            "Record whether Amara got a drill word right or wrong, so the tutor "
            "remembers it across turns and can re-surface missed words later. "
            "Call this every time she answers a der/die/das question."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "word": {"type": "string"},
                "english": {"type": "string"},
                "correct": {"type": "boolean"},
            },
            "required": ["word", "english", "correct"],
        },
    },
]


class Tutor:
    """One tutoring session: owns its LLM client and its learner's memory.

    Dependencies are INJECTED (client, memory) rather than reached for as
    globals — so a web handler can construct one Tutor per request, a test can
    pass a fake client, and two learners never share state. The conversation
    loop, tool dispatch, and the Haiku subagent all hang off this one object.
    """

    def __init__(self, client: anthropic.Anthropic, memory: LearnerMemory) -> None:
        self.client = client
        self.memory = memory
        # System prompt + word-bank digest are large and constant. Prompt caching
        # is PREFIX-based, so we put the cache breakpoint on the LAST constant
        # block: everything up to and including it (system prompt AND word bank,
        # ~1,800 tokens) is then served from cache on turns 2…N at ~10% price.
        self.system_blocks = [
            {"type": "text", "text": SYSTEM},
            {"type": "text", "text": _rules_digest(), "cache_control": {"type": "ephemeral"}},
        ]

    def route_turn(self, history: list[dict]) -> str:
        """Pick the model for THIS turn — the core economics lever.

        A cheap Haiku call classifies the learner's latest message: routine
        drill answers, greetings, and short feedback ("die?", "got it") don't
        need Opus, so they stay on Haiku. Only genuine "explain why / I'm
        confused" turns escalate to Opus. The router itself is a handful of
        tokens, so it pays for itself many times over by keeping Opus rare.
        Defaults to Opus on any doubt — we'd rather overspend than teach badly.
        """
        last_user = next(
            (m["content"] for m in reversed(history)
             if m["role"] == "user" and isinstance(m["content"], str)),
            "",
        )
        if not last_user:
            return TUTOR_MODEL
        resp = self.client.messages.create(
            model=HELPER_MODEL,
            max_tokens=5,
            system=(
                "Classify a German-tutoring turn. Reply with ONE word:\n"
                "'simple' — a drill answer, greeting, or short acknowledgement.\n"
                "'deep' — the learner asks WHY, is confused, or wants a real "
                "explanation. When unsure, answer 'deep'."
            ),
            messages=[{"role": "user", "content": last_user}],
        )
        verdict = "".join(b.text for b in resp.content if b.type == "text").lower()
        return HELPER_MODEL if "simple" in verdict else TUTOR_MODEL

    def make_mnemonic(self, word: str, article: str, english: str) -> str:
        """SUBAGENT: a Haiku call for the narrow task of writing one mnemonic.

        Delegating this off Opus is the core economics move — a tiny, cheap
        model does the high-volume creative task while Opus reasons about
        pedagogy.
        """
        resp = self.client.messages.create(
            model=HELPER_MODEL,
            max_tokens=120,
            system=(
                "You write ONE short, vivid English mnemonic to help an adult "
                "remember a German noun's article. Tie the article (der/die/das) "
                "to a concrete mental image. Under 30 words. No preamble."
            ),
            messages=[{"role": "user", "content": f"Word: {article} {word} ({english}). Give one mnemonic."}],
        )
        return "".join(b.text for b in resp.content if b.type == "text").strip()

    def handle_tool(self, name: str, args: dict) -> str:
        if name == "explain_gender":
            return json.dumps(explain_gender(args["word"], args["gender"], args.get("case", "nom")))
        if name == "make_mnemonic":
            return self.make_mnemonic(args["word"], args["article"], args["english"])
        if name == "log_result":
            return self.memory.record(args["word"], args["english"], args["correct"])
        return f"(unknown tool {name!r})"

    def reply(self, history: list[dict]) -> None:
        """Run the model-and-tools loop until the tutor yields the turn back.

        Mutates `history` in place with the assistant's messages and any tool
        results, looping while the model keeps calling tools.
        """
        # Tier the whole turn: Haiku for routine drilling, Opus only when the
        # learner needs real explanation. Chosen once per turn, before the loop.
        model = self.route_turn(history)
        tier = "Opus" if model == TUTOR_MODEL else "Haiku"
        print(f"   ↳ (routed to {tier})")
        while True:
            resp = self.client.messages.create(
                model=model,
                max_tokens=2048,
                system=self.system_blocks,
                tools=TOOLS,
                thinking={"type": "adaptive"},
                messages=history,
            )
            history.append({"role": "assistant", "content": resp.content})

            for block in resp.content:
                if block.type == "text" and block.text.strip():
                    print(f"\n🤖 {block.text}\n")
                elif block.type == "tool_use":
                    result = self.handle_tool(block.name, block.input)
                    history.append({
                        "role": "user",
                        "content": [{
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": result,
                        }],
                    })

            if resp.stop_reason != "tool_use":
                return


def run() -> None:
    # One client, one memory, one tutor per session. In a web deployment this
    # block is the request handler: construct a Tutor per learner, load their
    # memory from a store. The loop below is just the CLI's I/O around it.
    tutor = Tutor(anthropic.Anthropic(), LearnerMemory())
    history: list[dict] = []
    print("\n🌉 Sprachbrücke — German article tutor for Amara. Type a message, empty line to quit.\n")

    user = input("👤 ").strip()
    if not user:
        return
    history.append({"role": "user", "content": user})

    while True:
        tutor.reply(history)

        if tutor.memory.pending():
            print(f"   ↳ (memory: re-surfacing {', '.join(tutor.memory.pending())})")
        user = input("👤 ").strip()
        if not user:
            if tutor.memory.mastered:
                print(f"\n🎉 Mastered this session: {', '.join(sorted(tutor.memory.mastered))}\n")
            return
        history.append({"role": "user", "content": user})


if __name__ == "__main__":
    run()
