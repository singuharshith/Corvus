"""Validation helpers for frame and alert citations returned by the agent."""

import re


_REFERENCE_PATTERNS = (
    re.compile(r"(?<![\w.-])(?:[A-Za-z0-9][A-Za-z0-9._-]*:)?F\d{6,12}(?!\w)"),
    re.compile(
        r"(?<![\w.-])(?:A-[A-Za-z0-9_-]+|"
        r"[A-Za-z0-9][A-Za-z0-9._-]*:[A-Za-z][A-Za-z0-9_-]*:"
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?"
        r"(?:Z|[+-]\d{2}:\d{2})?)(?=$|[\s,;)\].])"
    ),
)


def citation_references(text: str) -> set[str]:
    """Extract supported frame and alert identifier forms from answer text."""
    return {
        reference
        for pattern in _REFERENCE_PATTERNS
        for reference in pattern.findall(text)
    }


def validate_citation_references(text: str, available: list[str]) -> set[str]:
    """Return frame/alert IDs in text that were not returned by local tools."""
    available_ids = set(available)
    invalid: set[str] = set()
    for reference in citation_references(text) - available_ids:
        if re.fullmatch(r"F\d{6,12}", reference):
            suffix_matches = [
                value
                for value in available_ids
                if value.rsplit(":", 1)[-1] == reference
            ]
            if len(suffix_matches) == 1:
                continue
        invalid.add(reference)
    return invalid
