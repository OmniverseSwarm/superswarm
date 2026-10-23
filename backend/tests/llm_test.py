import pytest

from superswarm import llm


@pytest.fixture
def env_file(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    monkeypatch.setattr(llm, "ENV_FILE", path)
    return path


def test_settings_come_only_from_the_env_file(env_file, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "from-shell")
    monkeypatch.setenv("MODEL_NAME", "from-shell")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://shell.example")
    env_file.write_text("OPENAI_API_KEY=sk-file\nMODEL_NAME=file-model\nOPENAI_BASE_URL=https://file.example/v1\n")

    assert llm.settings() == {
        "OPENAI_API_KEY": "sk-file",
        "MODEL_NAME": "file-model",
        "OPENAI_BASE_URL": "https://file.example/v1",
    }
    assert llm.configured()


def test_shell_variables_do_not_count_when_the_file_lacks_them(env_file, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://shell.example")
    env_file.write_text("OPENAI_API_KEY=sk-file\nMODEL_NAME=\n")

    assert llm.missing() == ["MODEL_NAME", "OPENAI_BASE_URL"]
    assert not llm.configured()


def test_missing_file_means_unconfigured_and_calls_fail_clearly(env_file):
    assert llm.missing() == ["OPENAI_API_KEY", "MODEL_NAME", "OPENAI_BASE_URL"]
    with pytest.raises(RuntimeError, match="set OPENAI_API_KEY, MODEL_NAME, OPENAI_BASE_URL in"):
        llm.call_tool("system", "user", [])


class FakeCompletions:
    """Records requests; replies with plain text first, then a tool call."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def create(self, **request):
        self.requests.append(request)
        tool_call = self.replies.pop(0)
        function = None if tool_call is None else type("F", (), {"name": tool_call[0], "arguments": tool_call[1]})
        calls = None if function is None else [type("C", (), {"function": function})]
        message = type("M", (), {"tool_calls": calls, "content": "thinking out loud"})
        return type("R", (), {"choices": [type("Ch", (), {"message": message})]})


@pytest.fixture
def fake_client(env_file, monkeypatch):
    env_file.write_text("OPENAI_API_KEY=sk\nMODEL_NAME=m\nOPENAI_BASE_URL=https://x.example\n")

    def install(replies):
        completions = FakeCompletions(replies)
        client = type("Client", (), {"chat": type("Chat", (), {"completions": completions})})
        monkeypatch.setattr(llm, "OpenAI", lambda **kwargs: client)
        return completions

    return install


def test_tool_choice_is_not_forced(fake_client):
    completions = fake_client([("wait", "{}")])

    assert llm.call_tool("sys", "user", [{"name": "wait"}]) == ("wait", {})
    assert "tool_choice" not in completions.requests[0]


def test_reply_without_tool_call_is_retried_with_a_nudge(fake_client):
    completions = fake_client([None, ("finish", '{"result": "done"}')])

    assert llm.call_tool("sys", "user", [{"name": "finish"}]) == ("finish", {"result": "done"})
    retry = completions.requests[1]["messages"]
    assert retry[-2] == {"role": "assistant", "content": "thinking out loud"}
    assert retry[-1] == {"role": "user", "content": llm.NUDGE}


def test_two_replies_without_tool_calls_fail(fake_client):
    fake_client([None, None])

    with pytest.raises(RuntimeError, match="model did not call a tool"):
        llm.call_tool("sys", "user", [])
