import pytest

from voice_agent_lab import corpus_wer, normalize_words, word_error_rate


def test_normalisation_drops_case_and_punctuation():
    assert normalize_words("Hello, World!  It's  ME.") == ["hello", "world", "it's", "me"]


def test_normalisation_keeps_numbers_whole():
    assert normalize_words("Pay $1,234.50 now.") == ["pay", "1234.50", "now"]


def test_normalisation_treats_curly_apostrophes_as_straight():
    assert normalize_words("it’s") == ["it's"]


def test_normalisation_keeps_non_latin_words_whole():
    # Devanagari vowel signs are combining marks, not letters
    assert normalize_words("नमस्ते दुनिया।") == ["नमस्ते", "दुनिया"]


def test_identical_text_has_no_errors():
    result = word_error_rate("check my order", "Check my order.")
    assert (result.substitutions, result.deletions, result.insertions) == (0, 0, 0)
    assert result.rate == 0.0


@pytest.mark.parametrize(
    "hypothesis, counts",
    [
        ("check the order", (1, 0, 0)),
        ("check order", (0, 1, 0)),
        ("check my new order", (0, 0, 1)),
        ("", (0, 3, 0)),
    ],
)
def test_each_kind_of_error_is_counted(hypothesis, counts):
    result = word_error_rate("check my order", hypothesis)
    assert (result.substitutions, result.deletions, result.insertions) == counts
    assert result.reference_words == 3
    assert result.rate == pytest.approx(sum(counts) / 3)


def test_rate_can_exceed_one():
    assert word_error_rate("yes", "yes yes yes").rate == 2.0


def test_rate_is_undefined_without_reference_words():
    assert word_error_rate("", "").errors == 0
    with pytest.raises(ValueError):
        word_error_rate("", "hello").rate


def test_corpus_rate_pools_errors_instead_of_averaging_rates():
    pairs = [("yes", "no"), ("one two three four five six seven eight nine", "one two three four five six seven eight nine")]
    result = corpus_wer(pairs)
    assert (result.errors, result.reference_words) == (1, 10)
    assert result.rate == pytest.approx(0.1)


def test_zero_width_joiners_do_not_split_words():
    assert normalize_words("क्‍ष नमस्‌ते") == ["क्ष", "नमस्ते"]
