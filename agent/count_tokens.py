"""Measure the constant context the tutor ships every turn — the economics number.

The PITCH claims the cached prefix (system prompt + word bank + tool schemas) is
~1.8k input tokens. This script proves it, using the API's own token counter
rather than a guess. Run it to verify the cost story before you trust it:

    python -m count_tokens        # from inside agent/, with agent/.env set

It prints the token count of exactly what `cache_control` covers, so the "we pay
this once per session" claim is auditable, not hand-waved.
"""
from __future__ import annotations

from pathlib import Path

import anthropic
from dotenv import load_dotenv

from main import SYSTEM, TOOLS, TUTOR_MODEL, _rules_digest

load_dotenv(Path(__file__).with_name(".env"))


def main() -> None:
    client = anthropic.Anthropic()
    # Mirror exactly what Tutor.reply sends: the two system blocks + tool schemas.
    # We count with a one-token user turn so the result is dominated by the
    # constant prefix we actually cache.
    count = client.messages.count_tokens(
        model=TUTOR_MODEL,
        system=[
            {"type": "text", "text": SYSTEM},
            {"type": "text", "text": _rules_digest()},
        ],
        tools=TOOLS,
        messages=[{"role": "user", "content": "."}],
    )
    print(f"Constant cached context: {count.input_tokens} input tokens")
    print("This is paid in full on turn 1, then served from cache (~10%) on turns 2…N.")


if __name__ == "__main__":
    main()
