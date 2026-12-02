"""Citation extraction and validation.

The prompt tells the model to cite each claim with the number of the retrieved
chunk it came from — ``[2]``, or ``[1][3]`` for two — and the project's whole
argument rests on those numbers being checkable. Until now nothing checked them:
the pipeline recorded ``refused`` and returned the text unexamined.

A citation that does not exist is not a cosmetic problem. ``[7]`` when five
chunks were retrieved points the reader at a source that was never shown, and in
a workplace-safety answer that is indistinguishable from an invented claim. The
check is cheap: the retrieved set is ordered, so the valid range is 1..len(sources).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: ``[1]``, ``[12]``. Deliberately narrow: the prompt asks for exactly this
#: form, and a looser pattern would treat prose in brackets as a citation.
CITATION_PATTERN = re.compile(r"\[(\d{1,3})\]")

#: Upper bound for a cited number, matching the three digits the pattern allows.
MAX_CITATION = 999


@dataclass(frozen=True)
class CitationReport:
    """What the answer cited, and whether every citation could exist."""

    cited: list[int]
    valid: list[int]
    invalid: list[int]

    @property
    def ok(self) -> bool:
        return not self.invalid


def extract_citations(answer: str) -> list[int]:
    """Every cited number, de-duplicated and in first-appearance order.

    Order is preserved so a reader-facing list reads like the answer. Repeated
    references to the same chunk are collapsed: an answer that cites ``[2]``
    three times relies on one source, not three.
    """
    seen: dict[int, None] = {}
    for match in CITATION_PATTERN.finditer(answer):
        number = int(match.group(1))
        seen.setdefault(number, None)
    return list(seen)


def validate_citations(answer: str, source_count: int) -> CitationReport:
    """Split the cited numbers into ones that can exist and ones that cannot.

    ``source_count`` is the number of chunks actually retrieved for this answer;
    valid citations are ``1..source_count`` because that is how the prompt
    numbers them.
    """
    if source_count < 0:
        raise ValueError("source_count must not be negative")

    cited = extract_citations(answer)
    valid = [number for number in cited if 1 <= number <= source_count]
    invalid = [number for number in cited if number < 1 or number > source_count]
    return CitationReport(cited=cited, valid=valid, invalid=invalid)
