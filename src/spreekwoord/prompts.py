"""Chat prompts for the rewriting task."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from spreekwoord.lexicon_filter import display_form

NO_CANDIDATES = "(geen)"


def format_candidates(entries: Sequence[Mapping]) -> str:
    if not entries:
        return NO_CANDIDATES
    # Quotes and "betekenis" instead of "form: meaning", which run v3 copied as a list.
    # display_form: one readable version, as run v7 copied "stam/boom" from the raw form.
    return "\n".join(f"- \"{display_form(e['canonical_form'])}\" (betekenis: {e['paraphrase']})" for e in entries)


def build_messages(text: str, candidates: Sequence[Mapping], settings: Mapping) -> list[dict]:
    """Conversational prompt in the format trl expects: a list of role/content messages."""
    user = settings["user"].format(candidates=format_candidates(candidates), text=text)
    messages = []
    if settings.get("system"):
        messages.append({"role": "system", "content": settings["system"]})
    messages.append({"role": "user", "content": user})
    return messages
