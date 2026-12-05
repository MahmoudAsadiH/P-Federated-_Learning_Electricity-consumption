import hashlib

import pytest

from fedload.data import download
from fedload.data.sources import RAW_FILES, RawFile


def fake_raw(content: bytes, name: str = "file.zip") -> RawFile:
    return RawFile("attachment", name, len(content), hashlib.sha256(content).hexdigest())


def test_raw_files_point_to_the_fluvius_portal():
    assert len(RAW_FILES) == 3
    for raw in RAW_FILES:
        assert raw.url.startswith("https://opendata.fluvius.be/")
        assert len(raw.sha256) == 64


def test_is_complete(tmp_path):
    content = b"quarter-hour values"
    raw = fake_raw(content)
    path = tmp_path / raw.filename
    assert not download.is_complete(path, raw)
    path.write_bytes(content[:-1])
    assert not download.is_complete(path, raw)
    path.write_bytes(content.replace(b"q", b"Q"))  # same size, other content
    assert download.is_complete(path, raw, check_hash=False)
    assert not download.is_complete(path, raw)
    path.write_bytes(content)
    assert download.is_complete(path, raw)


def test_download_skips_files_that_are_complete(tmp_path, monkeypatch):
    content = b"abc"
    raw = fake_raw(content)
    calls = []

    def fake_fetch(item, dest, timeout=60):
        calls.append(item.filename)
        dest.write_bytes(content)

    monkeypatch.setattr(download, "RAW_FILES", (raw,))
    monkeypatch.setattr(download, "fetch", fake_fetch)
    assert download.download_raw(tmp_path) == [tmp_path / raw.filename]
    assert download.download_raw(tmp_path) == [tmp_path / raw.filename]
    assert calls == [raw.filename]


def test_download_fails_on_changed_content(tmp_path, monkeypatch):
    raw = fake_raw(b"abc")
    monkeypatch.setattr(download, "RAW_FILES", (raw,))
    monkeypatch.setattr(download, "fetch", lambda item, dest, timeout=60: dest.write_bytes(b"abd"))
    with pytest.raises(RuntimeError, match="does not match"):
        download.download_raw(tmp_path)
    # the rejected file is not left where ingest would read it
    assert list(tmp_path.iterdir()) == []


def test_rejected_download_does_not_replace_a_good_file(tmp_path, monkeypatch):
    content = b"abc"
    raw = fake_raw(content)
    (tmp_path / raw.filename).write_bytes(content)
    monkeypatch.setattr(download, "RAW_FILES", (raw,))
    monkeypatch.setattr(download, "fetch", lambda item, dest, timeout=60: dest.write_bytes(b"abd"))
    with pytest.raises(RuntimeError, match="does not match"):
        download.download_raw(tmp_path, force=True)
    assert (tmp_path / raw.filename).read_bytes() == content
    assert [path.name for path in tmp_path.iterdir()] == [raw.filename]


def test_without_hash_check_a_changed_file_is_fetched_only_once(tmp_path, monkeypatch):
    raw = fake_raw(b"abc")
    calls = []

    def fake_fetch(item, dest, timeout=60):
        calls.append(item.filename)
        dest.write_bytes(b"a newer and longer version")

    monkeypatch.setattr(download, "RAW_FILES", (raw,))
    monkeypatch.setattr(download, "fetch", fake_fetch)
    for _ in range(3):
        assert download.download_raw(tmp_path, check_hash=False) == [tmp_path / raw.filename]
    assert calls == [raw.filename]
    assert (tmp_path / raw.filename).read_bytes() == b"a newer and longer version"
