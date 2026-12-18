import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from app.tools import shipping_cost, average, word_count, ChatMemory


def test_free_shipping_over_50():
    assert shipping_cost(60) == 0.0


def test_international_shipping():
    assert shipping_cost(20, "US") == 12.0


def test_average():
    assert average([2, 4]) == 3
    assert average([]) == 0.0


def test_word_count():
    assert word_count("the cat and the hat")["the"] == 2


def test_memory_limit():
    m = ChatMemory(limit=2)
    for t in "abc":
        m.add("user", t)
    assert [x["content"] for x in m.messages] == ["b", "c"]
