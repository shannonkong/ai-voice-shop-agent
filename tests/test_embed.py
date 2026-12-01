"""ensure_model_files(): the automatic pre-load check (no network needed: downloads are faked)."""
import pytest

from voiceshop.rag import embed


def _model_dir(root, tokenizer=True, weights=True, config=True):
    root.mkdir(parents=True, exist_ok=True)
    if config:
        (root / "config.json").write_text("{}")
    if weights:
        (root / "model.safetensors").write_bytes(b"x")
    if tokenizer:
        (root / "vocab.txt").write_text("[PAD]")
    return root


def _fake_hub(monkeypatch, dirs, offline_dir=None):
    """snapshot_download returns each dir in `dirs` in turn; an Exception item is raised."""
    import huggingface_hub
    calls = {"n": 0}

    def snapshot_download(name, ignore_patterns=None, local_files_only=False):
        if local_files_only:
            if offline_dir is None:
                raise OSError("not cached")
            return str(offline_dir)
        item = dirs[min(calls["n"], len(dirs) - 1)]
        calls["n"] += 1
        if isinstance(item, Exception):
            raise item
        return str(item)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    monkeypatch.setattr(huggingface_hub, "list_repo_files", lambda name: ["model.safetensors"])
    return calls


def test_complete_download_passes(tmp_path, monkeypatch):
    good = _model_dir(tmp_path / "good")
    _fake_hub(monkeypatch, [good])
    assert embed.ensure_model_files("org/model", log=lambda *_: None) == str(good)


def test_missing_tokenizer_is_named_not_hidden(tmp_path, monkeypatch):
    """The real-world failure: weights + config cached, tokenizer files never arrived."""
    bad = _model_dir(tmp_path / "bad", tokenizer=False)
    _fake_hub(monkeypatch, [bad])
    with pytest.raises(RuntimeError) as e:
        embed.ensure_model_files("org/model", log=lambda *_: None, _sleep=lambda s: None)
    assert "tokenizer files" in str(e.value) and "check_embedding_env.py" in str(e.value)


def test_retry_recovers_from_a_dropped_download(tmp_path, monkeypatch):
    good = _model_dir(tmp_path / "good")
    calls = _fake_hub(monkeypatch, [ConnectionError("reset"), good])
    logs = []
    assert embed.ensure_model_files("org/model", log=logs.append, _sleep=lambda s: None) == str(good)
    assert calls["n"] == 2 and "attempt 1/3" in logs[0]


def test_offline_uses_complete_cache(tmp_path, monkeypatch):
    cached = _model_dir(tmp_path / "cached")
    _fake_hub(monkeypatch, [ConnectionError("offline")], offline_dir=cached)
    assert embed.ensure_model_files("org/model", log=lambda *_: None, _sleep=lambda s: None) == str(cached)


def test_local_folder_checked_directly(tmp_path):
    good = _model_dir(tmp_path / "local")
    assert embed.ensure_model_files(str(good)) == str(good)
    with pytest.raises(FileNotFoundError, match="model weights"):
        embed.ensure_model_files(str(_model_dir(tmp_path / "noweights", weights=False)))
