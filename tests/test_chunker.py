import pytest

from voice_agent_lab import SentenceChunker, speakable_chunks


def chunk(text, size=None, **options):
    """Feed ``text`` in pieces of ``size`` characters and return every chunk."""
    chunker = SentenceChunker(**options)
    size = size or max(len(text), 1)
    out = []
    for i in range(0, len(text), size):
        out += chunker.push(text[i : i + size])
    return out + chunker.flush()


def test_sentence_is_released_as_soon_as_the_next_one_begins():
    chunker = SentenceChunker()
    assert chunker.push("Your order shipped.") == []  # could still be "shipped.5"
    assert chunker.push(" It") == ["Your order shipped."]
    assert chunker.push(" arrives Monday.") == []
    assert chunker.flush() == ["It arrives Monday."]
    assert chunker.flush() == []


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Sure! Which one? The red one.", ["Sure!", "Which one?", "The red one."]),
        ("Wait... Really?! Yes.", ["Wait...", "Really?!", "Yes."]),
        ('He said "stop." Then left.', ['He said "stop."', "Then left."]),
        ("First line\nSecond line", ["First line", "Second line"]),
        ("आपका ऑर्डर भेज दिया गया है। धन्यवाद।", ["आपका ऑर्डर भेज दिया गया है।", "धन्यवाद।"]),
        ("好的。明天见。", ["好的。", "明天见。"]),
    ],
)
def test_splits_at_sentence_ends(text, expected):
    assert chunk(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "The total is 3.50 dollars today",
        "Visit example.com for details",
        "Dr. Rao will see you",
        "It costs Rs. 500 in total",
        "Bring ID, e.g. a passport",
        "Ask for J. Smith at the desk",
        "1. Restart the router",
    ],
)
def test_periods_that_do_not_end_a_sentence(text):
    assert chunk(text) == [text]


@pytest.mark.parametrize("text", ["So am I. Next question.", "The answer is 5. Next question."])
def test_a_sentence_may_end_in_i_or_a_number(text):
    assert chunk(text)[1] == "Next question."


def test_long_sentence_is_cut_at_a_clause_break():
    text = "We can ship it today, or hold it until Friday when you are home"
    assert chunk(text, max_chars=30) == [
        "We can ship it today,",
        "or hold it until Friday when",
        "you are home",
    ]


def test_clause_cut_does_not_split_a_number():
    assert chunk("The price is 1,234 rupees for the year", max_chars=20) == [
        "The price is 1,234",
        "rupees for the year",
    ]


def test_text_without_spaces_is_cut_at_the_limit():
    assert chunk("a" * 25, max_chars=10) == ["a" * 10, "a" * 10, "a" * 5]


@pytest.mark.parametrize("size", [1, 2, 3, 7])
@pytest.mark.parametrize(
    "text",
    [
        'Dr. Rao said "go." It is 3.5 km... Really?! Yes\n\nBye. ',
        "好的。」然后。 One long clause, then another one that keeps going without a stop",
    ],
)
def test_result_does_not_depend_on_how_the_text_arrives(text, size):
    assert chunk(text, size, max_chars=30) == chunk(text, max_chars=30)


def test_blank_input_produces_nothing():
    assert chunk("") == []
    assert chunk("  \n \n") == []


def test_max_chars_must_be_positive():
    with pytest.raises(ValueError):
        SentenceChunker(max_chars=0)


def test_speakable_chunks_yields_before_the_source_is_exhausted():
    pulled = []

    def deltas():
        for piece in ["Hello", " there.", " How", " are", " you?"]:
            pulled.append(piece)
            yield piece

    chunks = speakable_chunks(deltas())
    assert next(chunks) == "Hello there."
    assert pulled == ["Hello", " there.", " How"]
    assert list(chunks) == ["How are you?"]


def test_closing_speakable_chunks_closes_the_source():
    closed = []

    def deltas():
        try:
            yield "One. "
            yield "Two. "
        finally:
            closed.append(True)

    source = deltas()  # kept referenced, so only an explicit close can end it
    chunks = speakable_chunks(source)
    assert next(chunks) == "One."
    chunks.close()
    assert closed == [True]


def test_speakable_chunks_accepts_a_plain_list():
    assert list(speakable_chunks(["Hi. ", "Bye."])) == ["Hi.", "Bye."]
