import os
import time

import numpy as np
import pytest

from veracache.cache import SemanticCache, namespace_for, prompt_hash
from veracache.store import MemoryStore, SQLiteStore, make_store


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def _exercise(store):
    a, b, c = unit([1, 0, 0]), unit([0.98, 0.2, 0]), unit([0, 1, 0])
    i = store.add("ns", "How do I sort a list?", prompt_hash("How do I sort a list?"), a, {"answer": 1}, 10, 20)
    store.add("other", "x", prompt_hash("x"), a, {"answer": 2})
    assert store.exact("ns", prompt_hash("  how do I SORT a list? ")).id == i
    res = store.search("ns", b, k=3)
    assert len(res) == 1 and res[0][0].id == i and res[0][1] > 0.97
    assert store.search("ns", c, k=1)[0][1] < 0.1
    store.touch(i)
    assert store.count() == 2
    store.add("ns", "temp", prompt_hash("temp"), c, {"answer": 3}, ttl=1)
    time.sleep(1.1)
    assert store.exact("ns", prompt_hash("temp")) is None  # expired
    store.clear()
    assert store.count() == 0


def test_memory_store():
    _exercise(MemoryStore(3))


def test_sqlite_store_persists(tmp_path):
    p = str(tmp_path / "c.db")
    s = SQLiteStore(p, 3)
    s.add("ns", "hello", prompt_hash("hello"), unit([1, 0, 0]), {"a": 1})
    s.close()
    s2 = SQLiteStore(p, 3)
    assert s2.exact("ns", prompt_hash("hello")).response == {"a": 1}
    s2.clear()
    _exercise(s2)


@pytest.mark.skipif(not os.getenv("VERACACHE_TEST_PG"), reason="set VERACACHE_TEST_PG=postgresql://... to run")
def test_pgvector_store():
    s = make_store(os.environ["VERACACHE_TEST_PG"], 3, table="vc_pytest")
    s.clear()
    _exercise(s)
    _features(s)
    s.clear()
    s.close()


def test_semantic_cache_decisions():
    st = MemoryStore(3)
    cache = SemanticCache(st, "semantic", use_guards=True)
    e = unit([1, 0, 0])
    st.add("ns", "Convert 5 km to miles", prompt_hash("Convert 5 km to miles"), e, {"r": 1})
    assert cache.lookup("ns", "convert 5 km to miles", e, 0.9).status == "HIT_EXACT"
    assert cache.lookup("ns", "How many miles is 5 km", unit([0.99, 0.1, 0]), 0.9).status == "HIT_SEMANTIC"
    d = cache.lookup("ns", "Convert 50 km to miles", unit([0.99, 0.1, 0]), 0.9)
    assert d.status == "MISS" and d.reason == "number_mismatch"
    assert cache.lookup("ns", "How many miles is 5 km", unit([0.5, 0.86, 0]), 0.9).status == "MISS"
    assert cache.lookup("ns", "weather today", e, 0.9).status == "BYPASS"
    assert SemanticCache(st, "exact").lookup("ns", "How many miles is 5 km", e, 0.5).status == "MISS"
    assert SemanticCache(st, "none").lookup("ns", "Convert 5 km to miles", e, 0.5).status == "MISS"


def test_namespace_depends_on_model_and_context():
    m1 = [{"role": "user", "content": "hi"}]
    m2 = [{"role": "system", "content": "be terse"}, {"role": "user", "content": "hi"}]
    assert namespace_for("a", m1) != namespace_for("b", m1)
    assert namespace_for("a", m1) != namespace_for("a", m2)
    assert namespace_for("a", m1) == namespace_for("a", [{"role": "user", "content": "other"}])


def _features(store):
    v = unit([1, 0, 0])
    store.add("a:1", "p1", prompt_hash("p1"), v, {"r": 1}, category="docs")
    store.add("a:1", "p2", prompt_hash("p2"), v, {"r": 2}, category="faq")
    store.add("b:1", "p3", prompt_hash("p3"), v, {"r": 3}, category="docs")
    store.add("legacyhash", "p4", prompt_hash("p4"), v, {"r": 4})  # pre-tenant namespace -> tenant "default"
    assert {e.prompt for e in store.entries(0, tenant="a")} == {"p1", "p2"}
    assert {e.prompt for e in store.entries(0, category="docs")} == {"p1", "p3"}
    assert [e.prompt for e in store.entries(0, tenant="default")] == ["p4"]
    assert store.delete(tenant="a", category="docs") == 1
    assert store.count() == 3
    time.sleep(0.01)
    store.touch(store.exact("a:1", prompt_hash("p2")).id)  # p2 most recently used
    assert store.evict_lru(2) == 1  # oldest unused (p3) goes
    assert {e.prompt for e in store.entries(0)} == {"p2", "p4"}
    assert store.delete(tenant="b") == 0


def test_memory_store_features():
    _features(MemoryStore(3))


def test_sqlite_store_features_and_migration(tmp_path):
    import sqlite3

    p = str(tmp_path / "old.db")
    db = sqlite3.connect(p)  # a v0.1 database without last_used
    db.execute("""CREATE TABLE vc_cache (id INTEGER PRIMARY KEY, namespace TEXT, prompt TEXT, prompt_hash TEXT,
        category TEXT, embedding BLOB, response TEXT, prompt_tokens INT, completion_tokens INT, created_at REAL,
        expires_at REAL, hits INT DEFAULT 0)""")
    db.commit()
    db.close()
    s = SQLiteStore(p, 3)
    assert s._db.execute("PRAGMA user_version").fetchone()[0] == 2
    _features(s)
    s.close()
    s2 = SQLiteStore(p, 3)  # reload after deletes keeps ids consistent
    assert {e.prompt for e in s2.entries(0)} == {"p2", "p4"}
    i = s2.add("a:1", "p5", prompt_hash("p5"), unit([0, 1, 0]), {"r": 5})
    assert i > max(e.id for e in s2.entries(0) if e.prompt != "p5")
