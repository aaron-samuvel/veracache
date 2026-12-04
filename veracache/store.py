"""Cache stores.

* PgVectorStore  - PostgreSQL + pgvector, HNSW index, cosine distance (production).
* SQLiteStore    - zero-setup fallback: SQLite file + numpy brute-force search.
* MemoryStore    - in-process, used by the evaluation harness and unit tests.

All share the same small interface so the proxy does not care which is used.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Entry:
    id: int
    namespace: str
    prompt: str
    prompt_hash: str
    response: dict
    category: str = "default"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    created_at: float = field(default_factory=time.time)
    expires_at: float | None = None
    hits: int = 0

    def expired(self, now: float | None = None) -> bool:
        return self.expires_at is not None and (now or time.time()) >= self.expires_at


def _expiry(ttl: int | None) -> float | None:
    return time.time() + ttl if ttl and ttl > 0 else None


class MemoryStore:
    def __init__(self, dim: int):
        self.dim = dim
        self._entries: list[Entry] = []
        self._vecs: list[np.ndarray] = []
        self._lock = threading.Lock()

    def add(
        self,
        namespace,
        prompt,
        prompt_hash,
        emb,
        response,
        prompt_tokens=0,
        completion_tokens=0,
        category="default",
        ttl=None,
    ) -> int:
        with self._lock:
            e = Entry(
                len(self._entries) + 1,
                namespace,
                prompt,
                prompt_hash,
                response,
                category,
                prompt_tokens,
                completion_tokens,
                expires_at=_expiry(ttl),
            )
            self._entries.append(e)
            self._vecs.append(np.asarray(emb, dtype=np.float32))
            return e.id

    def exact(self, namespace, prompt_hash) -> Entry | None:
        for e in reversed(self._entries):
            if e.namespace == namespace and e.prompt_hash == prompt_hash and not e.expired():
                return e
        return None

    def search(self, namespace, emb, k=3) -> list[tuple[Entry, float]]:
        if not self._entries:
            return []
        sims = np.vstack(self._vecs) @ np.asarray(emb, dtype=np.float32)
        now = time.time()
        out = []
        for i in np.argsort(-sims):
            e = self._entries[i]
            if e.namespace == namespace and not e.expired(now):
                out.append((e, float(sims[i])))
                if len(out) >= k:
                    break
        return out

    def touch(self, entry_id: int) -> None:
        self._entries[entry_id - 1].hits += 1

    def count(self) -> int:
        return sum(1 for e in self._entries if not e.expired())

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._vecs.clear()

    def purge_expired(self) -> int:
        return 0  # expired entries are simply skipped

    def close(self) -> None:
        pass


class SQLiteStore(MemoryStore):
    """Persists to SQLite; keeps vectors in RAM for numpy search (fine up to ~1e5 entries)."""

    def __init__(self, path: str, dim: int):
        super().__init__(dim)
        self.path = path
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("""CREATE TABLE IF NOT EXISTS vc_cache (
            id INTEGER PRIMARY KEY, namespace TEXT, prompt TEXT, prompt_hash TEXT, category TEXT,
            embedding BLOB, response TEXT, prompt_tokens INT, completion_tokens INT,
            created_at REAL, expires_at REAL, hits INT DEFAULT 0)""")
        self._db.commit()
        self._ids: list[int] = []
        for row in self._db.execute(
            "SELECT id,namespace,prompt,prompt_hash,category,embedding,response,"
            "prompt_tokens,completion_tokens,created_at,expires_at,hits FROM vc_cache"
        ):
            e = Entry(
                row[0], row[1], row[2], row[3], json.loads(row[6]), row[4], row[7], row[8], row[9], row[10], row[11]
            )
            self._entries.append(e)
            self._vecs.append(np.frombuffer(row[5], dtype=np.float32))

    def add(
        self,
        namespace,
        prompt,
        prompt_hash,
        emb,
        response,
        prompt_tokens=0,
        completion_tokens=0,
        category="default",
        ttl=None,
    ) -> int:
        v = np.asarray(emb, dtype=np.float32)
        exp = _expiry(ttl)
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO vc_cache(namespace,prompt,prompt_hash,category,embedding,response,prompt_tokens,"
                "completion_tokens,created_at,expires_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    namespace,
                    prompt,
                    prompt_hash,
                    category,
                    v.tobytes(),
                    json.dumps(response),
                    prompt_tokens,
                    completion_tokens,
                    time.time(),
                    exp,
                ),
            )
            self._db.commit()
            e = Entry(
                cur.lastrowid,
                namespace,
                prompt,
                prompt_hash,
                response,
                category,
                prompt_tokens,
                completion_tokens,
                expires_at=exp,
            )
            self._entries.append(e)
            self._vecs.append(v)
            return e.id

    def touch(self, entry_id: int) -> None:
        with self._lock:
            self._db.execute("UPDATE vc_cache SET hits=hits+1 WHERE id=?", (entry_id,))
            self._db.commit()
            for e in self._entries:
                if e.id == entry_id:
                    e.hits += 1

    def clear(self) -> None:
        with self._lock:
            self._db.execute("DELETE FROM vc_cache")
            self._db.commit()
            self._entries.clear()
            self._vecs.clear()

    def close(self) -> None:
        self._db.close()


class PgVectorStore:
    def __init__(self, dsn: str, dim: int, table: str = "vc_cache"):
        from pgvector.psycopg import register_vector
        from psycopg_pool import ConnectionPool

        if not re.fullmatch(r"[a-z_][a-z0-9_]*", table):
            raise ValueError("invalid table name")
        self.dim, self.table = dim, f"{table}_{dim}"  # one table per embedding size
        with __import__("psycopg").connect(dsn, autocommit=True) as c:
            c.execute("CREATE EXTENSION IF NOT EXISTS vector")

        def _configure(conn):
            register_vector(conn)
            conn.execute("SET hnsw.iterative_scan = relaxed_order")  # pgvector >= 0.8; filtered HNSW
            conn.commit()

        self.pool = ConnectionPool(dsn, min_size=1, max_size=8, configure=_configure, open=True)
        with self.pool.connection() as c:
            c.execute(f"""CREATE TABLE IF NOT EXISTS {self.table} (
                id BIGSERIAL PRIMARY KEY, namespace TEXT NOT NULL, prompt TEXT NOT NULL,
                prompt_hash TEXT NOT NULL, category TEXT NOT NULL DEFAULT 'default',
                embedding vector({dim}) NOT NULL, response JSONB NOT NULL,
                prompt_tokens INT DEFAULT 0, completion_tokens INT DEFAULT 0,
                created_at TIMESTAMPTZ DEFAULT now(), expires_at TIMESTAMPTZ, hits INT DEFAULT 0)""")
            c.execute(
                f"CREATE INDEX IF NOT EXISTS {self.table}_hnsw ON {self.table} USING hnsw (embedding vector_cosine_ops)"
            )
            c.execute(f"CREATE INDEX IF NOT EXISTS {self.table}_hash ON {self.table} (namespace, prompt_hash)")

    _COLS = (
        "id, namespace, prompt, prompt_hash, response, category, prompt_tokens, completion_tokens, "
        "extract(epoch from created_at), extract(epoch from expires_at), hits"
    )

    @staticmethod
    def _entry(r) -> Entry:
        return Entry(
            r[0],
            r[1],
            r[2],
            r[3],
            r[4],
            r[5],
            r[6],
            r[7],
            float(r[8]),
            float(r[9]) if r[9] is not None else None,
            r[10],
        )

    def add(
        self,
        namespace,
        prompt,
        prompt_hash,
        emb,
        response,
        prompt_tokens=0,
        completion_tokens=0,
        category="default",
        ttl=None,
    ) -> int:
        from psycopg.types.json import Jsonb

        with self.pool.connection() as c:
            r = c.execute(
                f"INSERT INTO {self.table}(namespace,prompt,prompt_hash,category,embedding,response,prompt_tokens,"
                "completion_tokens,expires_at) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,"
                "CASE WHEN %s::int > 0 THEN now() + make_interval(secs => %s::int) END) RETURNING id",
                (
                    namespace,
                    prompt,
                    prompt_hash,
                    category,
                    np.asarray(emb, dtype=np.float32),
                    Jsonb(response),
                    prompt_tokens,
                    completion_tokens,
                    ttl or 0,
                    ttl or 0,
                ),
            ).fetchone()
            return int(r[0])

    def exact(self, namespace, prompt_hash) -> Entry | None:
        with self.pool.connection() as c:
            r = c.execute(
                f"SELECT {self._COLS} FROM {self.table} WHERE namespace=%s AND prompt_hash=%s "
                "AND (expires_at IS NULL OR expires_at > now()) ORDER BY id DESC LIMIT 1",
                (namespace, prompt_hash),
            ).fetchone()
            return self._entry(r) if r else None

    def search(self, namespace, emb, k=3) -> list[tuple[Entry, float]]:
        with self.pool.connection() as c:
            rows = c.execute(
                f"SELECT {self._COLS}, 1 - (embedding <=> %s) AS sim FROM {self.table} "
                "WHERE namespace=%s AND (expires_at IS NULL OR expires_at > now()) "
                "ORDER BY embedding <=> %s LIMIT %s",
                (np.asarray(emb, dtype=np.float32), namespace, np.asarray(emb, dtype=np.float32), k),
            ).fetchall()
            return [(self._entry(r[:11]), float(r[11])) for r in rows]

    def touch(self, entry_id: int) -> None:
        with self.pool.connection() as c:
            c.execute(f"UPDATE {self.table} SET hits = hits + 1 WHERE id=%s", (entry_id,))

    def count(self) -> int:
        with self.pool.connection() as c:
            return int(
                c.execute(
                    f"SELECT count(*) FROM {self.table} WHERE expires_at IS NULL OR expires_at > now()"
                ).fetchone()[0]
            )

    def purge_expired(self) -> int:
        with self.pool.connection() as c:
            return c.execute(f"DELETE FROM {self.table} WHERE expires_at <= now()").rowcount

    def clear(self) -> None:
        with self.pool.connection() as c:
            c.execute(f"TRUNCATE {self.table}")

    def close(self) -> None:
        self.pool.close()


def make_store(database_url: str, dim: int, table: str = "vc_cache"):
    """postgresql://...  -> pgvector;  sqlite:///path.db -> SQLite;  memory:// -> in-memory."""
    if database_url.startswith(("postgresql://", "postgres://")):
        return PgVectorStore(database_url, dim, table)
    if database_url.startswith("sqlite:///"):
        return SQLiteStore(database_url[len("sqlite:///") :], dim)
    if database_url.startswith("memory://"):
        return MemoryStore(dim)
    raise ValueError(f"unsupported DATABASE_URL scheme: {database_url}")
