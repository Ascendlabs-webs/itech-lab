from llm.cache import Cache


def test_set_get_roundtrip():
    cache = Cache(ttl_seconds=60, max_entries=10)
    key = cache.make_key("chat", {"message": "Hello world"})
    cache.set(key, {"text": "hi"})
    assert cache.get(key) == {"text": "hi"}


def test_key_ignores_case_and_whitespace():
    first = Cache.make_key(
        "chat", {"message": "Hello   World", "history": []}
    )
    second = Cache.make_key(
        "chat", {"message": " hello world ", "history": []}
    )
    assert first == second


def test_expired_entry_is_dropped():
    cache = Cache(ttl_seconds=0, max_entries=10)
    key = cache.make_key("chat", {"message": "hi"})
    cache.set(key, {"text": "hi"})
    assert cache.get(key) is None


def test_max_entries_evicts_oldest():
    cache = Cache(ttl_seconds=60, max_entries=2)
    keys = [
        cache.make_key("chat", {"message": f"question {index}"})
        for index in range(3)
    ]
    for index, key in enumerate(keys):
        cache.set(key, {"text": f"answer {index}"})
    assert cache.get(keys[0]) is None
    assert cache.get(keys[1]) == {"text": "answer 1"}
    assert cache.get(keys[2]) == {"text": "answer 2"}


def test_persistence_roundtrip(tmp_path):
    path = tmp_path / "cache.json"
    first = Cache(ttl_seconds=60, max_entries=10, path=path)
    key = first.make_key("extract", {"text": "Rahul paid 500"})
    first.set(key, {"name": "Rahul"})

    second = Cache(ttl_seconds=60, max_entries=10, path=path)
    assert second.get(key) == {"name": "Rahul"}
