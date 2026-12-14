import pytest

from ego2skill.common.codex import CodexSession
from ego2skill.common.provider import overrides
from ego2skill.llm import codex_command


def test_api_mode_is_explicit_and_key_stays_out_of_arguments(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "secret-test-key")
    config = {"auth_mode": "api", "model": "operator-model", "home": str(tmp_path / "home")}
    session = CodexSession(config, tmp_path / "work", tmp_path / "session")
    for command in (session._command(None, tmp_path / "answer", ()),
                    codex_command(config, tmp_path / "answer")):
        assert 'model_provider="server_openai"' in command
        assert "operator-model" in command
        assert "secret-test-key" not in repr(command)
        assert any("https://api.openai.com/v1" in part for part in command)


def test_api_mode_does_not_fall_back_to_personal_login(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        overrides({"auth_mode": "api"})


def test_original_chatgpt_mode_remains_available():
    assert overrides({"auth_mode": "chatgpt"}) == []
