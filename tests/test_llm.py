import pytest

from voice_agent_lab import FakeLLM, LLMError, LLMProvider, Message

HELLO = [Message("user", "hello")]


def test_reply_arrives_in_word_sized_pieces_that_rejoin_exactly():
    reply = " Your order shipped.\nAnything else?"
    pieces = list(FakeLLM([reply]).stream(HELLO))
    assert pieces == [" ", "Your ", "order ", "shipped.\n", "Anything ", "else?"]
    assert "".join(pieces) == reply


def test_replies_are_used_in_order_and_requests_recorded():
    llm = FakeLLM(["one", "two"])
    first = llm.stream(HELLO)
    second = llm.stream([Message("user", "again")])
    assert (list(second), list(first)) == (["two"], ["one"])  # assigned at request time
    assert llm.requests == [HELLO, [Message("user", "again")]]


def test_running_out_of_replies_is_an_error():
    with pytest.raises(LLMError):
        FakeLLM([]).stream(HELLO)


def test_satisfies_the_provider_interface():
    assert isinstance(FakeLLM([]), LLMProvider)


def test_unknown_role_is_rejected():
    with pytest.raises(ValueError):
        Message("bot", "hi")
