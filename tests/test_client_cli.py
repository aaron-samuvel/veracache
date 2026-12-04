"""Client + CLI against the in-process app (fake embedder / upstream from test_app)."""

import json

import httpx
from fastapi.testclient import TestClient

from tests.test_app import FakeEmbedder, upstream
from veracache import app as appmod
from veracache import cli
from veracache.client import VeraCacheClient, VeraCacheError
from veracache.config import Settings
from veracache.store import MemoryStore


def make(tmp_path, **kw):
    appmod.OVERRIDES.update(
        verifier=None,
        settings=Settings(
            _env_file=None, calibration_file=str(tmp_path / "x.json"), llm_model="fake-llm", embed_model="fake", **kw
        ),
        embedder=FakeEmbedder(),
        store=MemoryStore(64),
        transport=httpx.MockTransport(upstream),
    )
    return TestClient(appmod.app)


def test_client_roundtrip(tmp_path):
    with make(tmp_path) as tc:
        vc = VeraCacheClient(transport=None)
        vc.http = tc  # TestClient is an httpx.Client
        assert vc.chat("What is a heap?").cache_status == "MISS"
        r = vc.chat("What is a heap?", tag="ds")
        assert r.cache_status == "HIT_EXACT" and r.text == "answer to What is a heap?"
        assert "".join(vc.stream("What is a heap?")) == "answer to What is a heap?"
        assert vc.stats()["hits"] == 2
        assert vc.import_items([{"prompt": "Ping?", "response": "Pong."}])["imported"] == 1
        assert vc.chat("Ping?").text == "Pong."
        f = tmp_path / "out.jsonl"
        assert vc.export_file(f) == 2 and json.loads(f.read_text().splitlines()[0])["prompt"]
        assert vc.clear(category="default")["deleted"] == 2
        assert vc.entries() == []
        try:
            vc.chat(messages=[])
        except VeraCacheError as e:
            assert e.status == 400
        else:
            raise AssertionError


def test_cli_calibrate(tmp_path):
    p = tmp_path / "pairs.csv"
    rows = ["text_a,text_b,label"]
    for i in range(60):
        rows.append(f"how do i sort list {i},sort list {i} how do i,1")
        rows.append(f"capital of country{i},population of country{i},0")
    p.write_text("\n".join(rows))
    out = tmp_path / "cal.json"
    res = cli.calibrate_pairs(str(p), str(out), [0.05], embedder=FakeEmbedder())
    assert res["pairs"] == 120 and res["calibration_key"] == "fake" and out.exists()
    assert res["feasible"]["0.05"] is True and res["thresholds"]["0.05"] > 0.5


def test_cli_commands(tmp_path, capsys, monkeypatch):
    with make(tmp_path) as tc:
        monkeypatch.setattr(cli, "VeraCacheClient", lambda *a, **k: _Wrapped(tc))
        f = tmp_path / "warm.jsonl"
        f.write_text(json.dumps({"prompt": "Hi?", "response": "Hello!"}) + "\n")
        assert cli.main(["import", str(f)]) == 0
        assert cli.main(["ask", "Hi?"]) == 0
        assert "Hello!" in capsys.readouterr().out
        assert cli.main(["stats"]) == 0 and '"hits": 1' in capsys.readouterr().out
        assert cli.main(["clear"]) == 2  # refuses without --yes
        assert cli.main(["clear", "--yes"]) == 0
        assert cli.main(["purge"]) == 0


class _Wrapped(VeraCacheClient):
    def __init__(self, tc):
        self.http = tc

    def close(self):
        pass
