"""Cut a streaming reply into pieces that can be spoken one at a time.

Speech synthesis sounds natural when it gets whole sentences, but waiting for
the whole reply leaves the caller in silence. :class:`SentenceChunker` releases
each sentence as soon as it is certainly finished.

A sentence ends at ``. ! ? …`` followed by whitespace, at ``। ॥ 。 ！ ？`` (no
whitespace needed), or at a line break. The character after the punctuation has
to be seen first, so that "3.5" and "example.com" stay whole. A sentence longer
than ``max_chars`` is cut at a comma, semicolon or colon, failing that at a
space.

Known limits, all from using rules rather than a language model:

* Only a short list of English abbreviations is recognised. Others, such as
  "approx. five", are split in two.
* A single capital letter before a period is read as an initial, so a sentence
  ending "plan B." joins the next one.
* A chunk that starts with a bare number and a period is read as a list marker,
  so the answer "42. Anything else?" stays together.
"""

from __future__ import annotations

from typing import Iterable, Iterator

_NEEDS_SPACE = ".!?…"
_STANDALONE = "।॥。！？"
_TERMINATORS = _NEEDS_SPACE + _STANDALONE
_CLOSERS = "\"')]}”’」』）"
_ABBREVIATIONS = frozenset({"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "rs", "vs", "e.g", "i.e"})


class SentenceChunker:
    """Push text deltas in, get complete chunks out, then :meth:`flush` at the end."""

    def __init__(self, max_chars: int = 200) -> None:
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        self.max_chars = max_chars
        self._buffer = ""

    def push(self, delta: str) -> list[str]:
        self._buffer = (self._buffer + delta).lstrip()
        chunks: list[str] = []
        while True:
            end = _sentence_end(self._buffer)
            if end is None or end > self.max_chars:
                if len(self._buffer) <= self.max_chars:
                    return chunks
                end = _forced_cut(self._buffer, self.max_chars)
            chunks.append(self._buffer[:end].rstrip())
            self._buffer = self._buffer[end:].lstrip()

    def flush(self) -> list[str]:
        """Return whatever is left, once the reply is complete."""
        rest, self._buffer = self._buffer.rstrip(), ""
        return [rest] if rest else []


def speakable_chunks(deltas: Iterable[str], max_chars: int = 200) -> Iterator[str]:
    """Chunk a stream of deltas, yielding each chunk as soon as it is complete.

    If the source fails, the unfinished sentence is not yielded. Closing this
    iterator also closes the source, so an interrupted reply stops generating.
    """
    chunker = SentenceChunker(max_chars)
    try:
        for delta in deltas:
            yield from chunker.push(delta)
        yield from chunker.flush()
    finally:
        close = getattr(deltas, "close", None)
        if close:
            close()


def _sentence_end(text: str) -> int | None:
    """Length of the first sentence in ``text``, or ``None`` if none is complete."""
    for start, char in enumerate(text):
        if char == "\n":
            return start + 1
        if char not in _TERMINATORS:
            continue
        end = start + 1
        while end < len(text) and text[end] in _TERMINATORS + _CLOSERS:
            end += 1
        if end == len(text):
            return None  # the next delta may continue this
        if any(mark in _STANDALONE for mark in text[start:end]):
            return end
        if text[end].isspace() and not _is_abbreviation(text, start):
            return end
    return None


def _is_abbreviation(text: str, period: int) -> bool:
    """Whether the mark at ``period`` belongs to the word before it."""
    if text[period] != "." or text[period + 1] == ".":
        return False
    before = text[:period]
    words = before.split()
    if not words or before[-1].isspace():
        return False
    word = words[-1].lstrip("\"'([{“‘")
    if word.lower() in _ABBREVIATIONS:
        return True
    if len(word) == 1 and word.isupper() and word != "I":
        return True
    return len(words) == 1 and word.isdigit()


def _forced_cut(text: str, limit: int) -> int:
    """Where to cut a sentence longer than ``limit`` (``len(text) > limit``)."""
    for index in range(limit - 1, 0, -1):
        if text[index] in ",;:" and text[index + 1].isspace():
            return index + 1
    for index in range(limit, 0, -1):
        if text[index].isspace():
            return index
    return limit
