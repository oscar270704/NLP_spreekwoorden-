"""Chat prompts for the rewriting task."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from spreekwoord.lexicon_filter import display_form

NO_CANDIDATES = "(geen)"
CANDIDATE_STYLES = ("list", "numbered")


def format_candidates(entries: Sequence[Mapping], style: str = "list") -> str:
    """`list`: one "- form (betekenis: ...)" per line. `numbered`: "1. form (betekenis: ...)", for the
    choice task (reward mode choice), where the answer names a candidate by its number."""
    if style not in CANDIDATE_STYLES:
        raise ValueError(f"prompt.candidate_style must be one of {CANDIDATE_STYLES}, got {style!r}")
    if not entries:
        return NO_CANDIDATES
    # Quotes and "betekenis" instead of "form: meaning", which run v3 copied as a list.
    # display_form: one readable version, as run v7 copied "stam/boom" from the raw form.
    lines = [f"\"{display_form(e['canonical_form'])}\" (betekenis: {e['paraphrase']})" for e in entries]
    if style == "numbered":
        return "\n".join(f"{i}. {line}" for i, line in enumerate(lines, start=1))
    return "\n".join(f"- {line}" for line in lines)


def build_messages(text: str, candidates: Sequence[Mapping], settings: Mapping) -> list[dict]:
    """Conversational prompt in the format trl expects: a list of role/content messages. The user
    template may also use {last_sentence} (reward mode choice: the sentence the moral rule looks at)."""
    listed = format_candidates(candidates, settings.get("candidate_style", "list"))
    fields = {"candidates": listed, "text": text}
    if "{last_sentence}" in settings["user"]:
        from spreekwoord.insertion import sentences

        parts = sentences(text)
        fields["last_sentence"] = parts[-1] if parts else ""
    user = settings["user"].format(**fields)
    messages = []
    if settings.get("system"):
        messages.append({"role": "system", "content": settings["system"]})
    messages.append({"role": "user", "content": user})
    return messages
