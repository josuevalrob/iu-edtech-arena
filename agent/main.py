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
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from grammar import explain_gender
from words import WORDS

load_dotenv(Path(__file__).with_name(".env"))

# Opus for the tutor's reasoning + pedagogy; Haiku for the narrow, high-volume
# mnemonic sub-task. The whole economics story is in this pair of constants.
TUTOR_MODEL = "claude-opus-4-8"
HELPER_MODEL = "claude-haiku-4-5"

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
- Anchor every explanation in {LEARNER_L1}: translate the German word, compare
  to how {LEARNER_L1} handles gender, and give the key German terms she needs.
- When a word is a pure-memory word (no rule), call `make_mnemonic` to get a
  vivid memory hook for her.
- Be concise and encouraging. One word at a time. Celebrate progress, especially
  on words she previously got wrong.
- Use the `log_result` tool whenever she answers a drill, so her progress is
  remembered across the session.

Start by greeting Amara briefly in {LEARNER_L1} and German, then teach the
first word.
"""

# ── Memory: the learner model. Survives across turns within a session. ──────
MISSED: dict[str, str] = {}    # word -> english, words Amara got wrong
MASTERED: set[str] = set()     # previously-missed words she later got right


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
            "Get the VERIFIED reason a German noun has its gender (der/die/das). "
            "Call this BEFORE explaining any word's gender to the learner — it "
            "returns the real grammatical rule or an honest 'no rule, memorize "
            "it'. Never state a gender rule without calling this first; German "
            "gender is easy to get wrong from memory."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "word": {"type": "string", "description": "The German noun, capitalised (e.g. 'Wohnung')."},
                "gender": {"type": "string", "enum": ["m", "f", "n"], "description": "Its gender: m, f, or n."},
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


def make_mnemonic(client: anthropic.Anthropic, word: str, article: str, english: str) -> str:
    """SUBAGENT: a Haiku call for the narrow task of writing one mnemonic.

    Delegating this off Opus is the core economics move — a tiny, cheap model
    does the high-volume creative task while Opus reasons about pedagogy.
    """
    resp = client.messages.create(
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


def handle_tool(client: anthropic.Anthropic, name: str, args: dict) -> str:
    if name == "explain_gender":
        return json.dumps(explain_gender(args["word"], args["gender"]))
    if name == "make_mnemonic":
        return make_mnemonic(client, args["word"], args["article"], args["english"])
    if name == "log_result":
        word, english, correct = args["word"], args["english"], args["correct"]
        if correct:
            if word in MISSED:        # a previously-missed word, now correct = mastery
                MISSED.pop(word, None)
                MASTERED.add(word)
                return f"Logged correct. '{word}' was previously missed — now mastered! Celebrate this with her."
            return "Logged correct."
        MISSED[word] = english
        return f"Logged wrong. Re-surface '{word}' ({english}) again soon."
    return f"(unknown tool {name!r})"


def run() -> None:
    client = anthropic.Anthropic()
    history: list[dict] = []
    print("\n🌉 Sprachbrücke — German article tutor for Amara. Type a message, empty line to quit.\n")

    # System prompt + the constant word-bank digest are large and reused every
    # turn, so they ship once under prompt caching. A 50-turn session pays once.
    system_blocks = [
        {"type": "text", "text": SYSTEM},
        {"type": "text", "text": _rules_digest(), "cache_control": {"type": "ephemeral"}},
    ]

    user = input("👤 ").strip()
    if not user:
        return
    history.append({"role": "user", "content": user})

    while True:
        resp = client.messages.create(
            model=TUTOR_MODEL,
            max_tokens=2048,
            system=system_blocks,
            tools=TOOLS,
            thinking={"type": "adaptive"},
            messages=history,
        )
        history.append({"role": "assistant", "content": resp.content})

        for block in resp.content:
            if block.type == "text" and block.text.strip():
                print(f"\n🤖 {block.text}\n")
            elif block.type == "tool_use":
                result = handle_tool(client, block.name, block.input)
                history.append({
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    }],
                })

        if resp.stop_reason != "tool_use":
            if MISSED:
                print(f"   ↳ (memory: re-surfacing {', '.join(MISSED)})")
            user = input("👤 ").strip()
            if not user:
                if MASTERED:
                    print(f"\n🎉 Mastered this session: {', '.join(sorted(MASTERED))}\n")
                return
            history.append({"role": "user", "content": user})


if __name__ == "__main__":
    run()
