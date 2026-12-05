import pytest

from voice_agent_lab import NormalizerConfig, normalize_for_speech
from voice_agent_lab.normalize import number_to_words


@pytest.mark.parametrize(
    "number, words",
    [
        (0, "zero"),
        (7, "seven"),
        (19, "nineteen"),
        (40, "forty"),
        (42, "forty-two"),
        (100, "one hundred"),
        (305, "three hundred five"),
        (1_234, "one thousand two hundred thirty-four"),
        (1_000_000, "one million"),
        (2_000_000_015, "two billion fifteen"),
    ],
)
def test_number_to_words(number, words):
    assert number_to_words(number) == words


@pytest.mark.parametrize(
    "number, words",
    [
        (1_500, "one thousand five hundred"),
        (150_000, "one lakh fifty thousand"),
        (23_000_000, "two crore thirty lakh"),
        (1_500_000_000, "one hundred fifty crore"),
    ],
)
def test_number_to_words_with_indian_grouping(number, words):
    assert number_to_words(number, indian=True) == words


@pytest.mark.parametrize("number", [-1, 10**15])
def test_number_to_words_rejects_what_it_cannot_name(number):
    with pytest.raises(ValueError):
        number_to_words(number)


def check(cases, **config):
    for written, spoken in cases:
        assert normalize_for_speech(written, NormalizerConfig(**config)) == spoken, written


def test_money():
    check(
        [
            ("$1,234.50", "one thousand two hundred thirty-four dollars and fifty cents"),
            ("It is $1.", "It is one dollar."),
            ("$0.05", "five cents"),
            ("$20.00", "twenty dollars"),
            ("$2.5", "two dollars and fifty cents"),
            ("₹1,50,000", "one lakh fifty thousand rupees"),
            ("Rs. 500, please", "five hundred rupees, please"),
            ("Rs 1.01", "one rupee and one paisa"),
            ("-$5", "minus five dollars"),
            ("$5 million", "five million dollars"),
            ("$2.5 billion", "two point five billion dollars"),
            ("₹3 crore", "three crore rupees"),
        ]
    )


def test_dates_default_to_day_first():
    check(
        [
            ("Due 12/03.", "Due March twelfth."),
            ("on 12/03/2026", "on March twelfth, twenty twenty-six"),
            ("on 1/2/2005", "on February first, two thousand five"),
            ("2026-12-05", "December fifth, twenty twenty-six"),
            ("31/01/1900", "January thirty-first, nineteen hundred"),
            ("02/01/1905", "January second, nineteen oh five"),
        ]
    )


def test_dates_can_be_read_month_first():
    check([("12/03", "December third"), ("2026-12-05", "December fifth, twenty twenty-six")], date_order="MDY")


@pytest.mark.parametrize(
    "text",
    ["31/02/2026", "13/13", "open 24/7", "add 1/2 cup", "version 3.11.4", "12/03/26", "A4 paper", "COVID-19", "5-10"],
)
def test_what_is_not_recognised_is_left_alone(text):
    assert normalize_for_speech(text) == text


def test_times():
    check(
        [
            ("at 3:05 pm.", "at three oh five PM."),
            ("at 10:00", "at ten o'clock"),
            ("at 14:30", "at two thirty PM"),
            ("at 00:15", "at twelve fifteen AM"),
            ("at 9:45 A.M. today", "at nine forty-five AM today"),
            ("at 9 pm", "at nine PM"),
        ]
    )


def test_plain_numbers_percentages_and_ordinals():
    check(
        [
            ("You have 3 items.", "You have three items."),
            ("12.5% off", "twelve point five percent off"),
            ("It is -4 outside", "It is minus four outside"),
            ("1,234 people", "one thousand two hundred thirty-four people"),
            ("3.05 km", "three point zero five km"),
            ("the 1st, 22nd and 30th", "the first, twenty-second and thirtieth"),
            ("In 2026, we moved.", "In two thousand twenty-six, we moved."),
        ]
    )


def test_identifiers_and_phone_numbers_are_read_digit_by_digit():
    check(
        [
            ("order 12345678", "order one two three four five six seven eight"),
            ("code 0042.", "code zero zero four two."),
            (
                "call +91 98765 43210.",
                "call plus nine one, nine eight seven six five, four three two one zero.",
            ),
        ]
    )


def test_markup_from_a_chat_model_is_removed():
    check(
        [
            ("**Done.** Use `reset` now", "Done. Use reset now"),
            ("- Restart the router", "Restart the router"),
            ("## Summary", "Summary"),
            ("It is *very* quick", "It is very quick"),
            ("5 * 3 * 2", "five * three * two"),
        ]
    )


def test_unknown_date_order_is_rejected():
    with pytest.raises(ValueError):
        NormalizerConfig(date_order="YMD")


@pytest.mark.parametrize(
    "text",
    [
        "$5-10",
        "$5k",
        "US$5",
        "$999999999999999999",
        "10:30-11:30",
        "+5 degrees",
        "call __init__ first",
        "कीमत १२ है",
    ],
)
def test_partly_understood_text_is_not_half_rewritten(text):
    assert normalize_for_speech(text) == text


def test_rupee_amounts_written_with_the_only_mark():
    check([("Pay Rs.500/- today", "Pay five hundred rupees today")])


def test_phone_number_with_a_bracketed_area_code():
    check([("+1 (555) 010-9999", "plus one, five five five, zero one zero, nine nine nine nine")])


def test_phone_number_written_without_separators_is_one_group():
    check([("+919876543210", "plus nine one nine eight seven six five four three two one zero")])
