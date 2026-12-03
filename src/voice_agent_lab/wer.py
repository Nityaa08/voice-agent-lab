"""Word error rate (WER), the standard accuracy measure for speech-to-text.

``WER = (substitutions + deletions + insertions) / words in the reference``,
using the alignment that needs the fewest edits. Both texts are normalised
first, so capital letters and punctuation do not count as mistakes.

Known limits: number words and digits are not unified ("four" and "4" differ),
every word weighs the same (a wrong digit counts as much as a wrong "the"),
and languages written without spaces need a different tokeniser.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable

_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")


def normalize_words(text: str) -> list[str]:
    """Lower-case words without punctuation. Apostrophes and decimal points inside words stay."""
    text = unicodedata.normalize("NFC", text).casefold().replace("’", "'")
    text = text.replace("\u200c", "").replace("\u200d", "")  # invisible joiners
    text = _THOUSANDS.sub("", text)
    chars = []
    for i, char in enumerate(text):
        # letters, combining marks (vowel signs) and numbers make up words
        if unicodedata.category(char)[0] in "LMN":
            chars.append(char)
            continue
        before, after = text[i - 1 : i], text[i + 1 : i + 2]
        inside_word = char == "'" and before.isalpha() and after.isalpha()
        decimal_point = char == "." and before.isdigit() and after.isdigit()
        chars.append(char if inside_word or decimal_point else " ")
    return "".join(chars).split()


@dataclass(frozen=True)
class WERResult:
    substitutions: int
    deletions: int
    insertions: int
    reference_words: int

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def rate(self) -> float:
        """Errors per reference word. Above 1.0 is possible when words are inserted."""
        if self.reference_words:
            return self.errors / self.reference_words
        if self.errors:
            raise ValueError("WER is undefined for an empty reference")
        return 0.0


def word_error_rate(reference: str, hypothesis: str) -> WERResult:
    """Compare what was said (``reference``) with what was transcribed (``hypothesis``)."""
    ref, hyp = normalize_words(reference), normalize_words(hypothesis)
    # Each cell is (total edits, substitutions, deletions, insertions) for a
    # reference prefix (row) against a hypothesis prefix (column).
    row = [(j, 0, 0, j) for j in range(len(hyp) + 1)]
    for i, ref_word in enumerate(ref, start=1):
        previous, row = row, [(i, 0, i, 0)]
        for j, hyp_word in enumerate(hyp, start=1):
            cost, subs, dels, ins = previous[j - 1]
            wrong = int(ref_word != hyp_word)
            diagonal = (cost + wrong, subs + wrong, dels, ins)
            cost, subs, dels, ins = previous[j]
            deletion = (cost + 1, subs, dels + 1, ins)
            cost, subs, dels, ins = row[j - 1]
            insertion = (cost + 1, subs, dels, ins + 1)
            row.append(min(diagonal, deletion, insertion, key=lambda cell: cell[0]))
    _, subs, dels, ins = row[-1]
    return WERResult(subs, dels, ins, len(ref))


def corpus_wer(pairs: Iterable[tuple[str, str]]) -> WERResult:
    """WER over many ``(reference, hypothesis)`` pairs.

    Errors and reference words are summed before dividing, so a one-word
    utterance does not weigh as much as a long one.
    """
    results = [word_error_rate(ref, hyp) for ref, hyp in pairs]
    return WERResult(
        sum(r.substitutions for r in results),
        sum(r.deletions for r in results),
        sum(r.insertions for r in results),
        sum(r.reference_words for r in results),
    )
