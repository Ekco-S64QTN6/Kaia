"""Exercise the actual CLI dispatcher without Ollama, a database or a terminal."""

from types import SimpleNamespace

import pytest

import main


@pytest.mark.parametrize("query,expected", [
    ("status", "system_status"), ("write a story", "text_generation"),
    ("compose a poem", "text_generation"), ("tell me a story about robots", "text_generation"),
    ("ls -la", "command"),
])
def test_heuristics(query, expected):
    assert main.classify_intent_heuristically(query) == {"action": expected, "content": query}


def test_creative_request_reaches_chat_and_logs_the_reply(monkeypatch):
    seen = []
    state = SimpleNamespace(user_id="unit", sql_rag_enabled=True)
    monkeypatch.setattr(main.database_utils, "log_interaction", lambda **kw: seen.append(kw))
    monkeypatch.setattr(main, "handle_chat", lambda s, content, start: f"story for {content}")
    main.process_user_input(state, "write a story", main.action_handlers())
    assert seen == [{"user_id": "unit", "user_query": "write a story",
                     "kaia_response": "story for write a story", "response_type": "text_generation"}]


def test_failed_database_start_still_allows_chat(monkeypatch):
    state = SimpleNamespace(user_id="unit", sql_rag_enabled=True)
    monkeypatch.setattr(main.database_utils, "initialize_db", lambda: False)
    monkeypatch.setattr(main.database_utils, "log_interaction", lambda **kw: pytest.fail("DB unavailable"))
    monkeypatch.setattr(main.database_utils, "ensure_user", lambda *args: pytest.fail("DB unavailable"))
    main.initialize_sql_engine(state)
    assert not state.sql_rag_enabled
    seen = []
    main.process_user_input(state, "compose a poem", {"text_generation": lambda s, q, t: seen.append(q)})
    assert seen == ["compose a poem"]


def test_failed_index_rebuild_keeps_working_index(monkeypatch):
    state = SimpleNamespace(index=object(), vector_store=object())
    old = state.index
    monkeypatch.setattr(main, "build_or_load_index", lambda *a, **kw: None)
    monkeypatch.setattr(main, "setup_chat_engines", lambda s: pytest.fail("discarded active engines"))
    assert "failed" in main.handle_rebuild_index(state, "").lower()
    assert state.index is old


def test_persona_handler_uses_the_current_session(capsys):
    state = SimpleNamespace(kaia_persona_content="session persona")
    assert main.action_handlers()["get_persona_content"](state, "") == state.kaia_persona_content
    assert state.kaia_persona_content in capsys.readouterr().out


def test_memory_planner_rejects_an_unstructured_reply_before_access(monkeypatch):
    response = SimpleNamespace(raise_for_status=lambda: None,
                               json=lambda: {"message": {"content": '{"sql":"arbitrary text"}'}})
    monkeypatch.setattr(main.requests, "post", lambda *a, **kw: response)
    monkeypatch.setattr(main.database_utils, "get_session", lambda: pytest.fail("query reached the database"))
    assert "Unsupported" in main.handle_sql_query(SimpleNamespace(user_id="unit"), "lookup")


def test_model_check_recovers_and_refreshes_without_chat_fallback_for_embeddings(monkeypatch):
    utils = main.utils
    responses = iter([utils.requests.ConnectionError(), ["mistral:instruct"], ["embed:latest"]])
    clock = [0.0]

    def get_models(*args, **kwargs):
        result = next(responses)
        if isinstance(result, Exception):
            raise result
        return SimpleNamespace(raise_for_status=lambda: None,
                               json=lambda: {"models": [{"name": name} for name in result]})

    monkeypatch.setattr(utils.requests, "get", get_models)
    monkeypatch.setattr(utils, "monotonic", lambda: clock[0])
    utils._available_models.cache_clear()
    try:
        assert utils.check_ollama_model_availability("mistral:instruct")[1]
        assert utils.check_ollama_model_availability("mistral:instruct") == ("mistral:instruct", None)
        assert utils.check_ollama_model_availability("embed:latest")[1]
        clock[0] += 31
        assert utils.check_ollama_model_availability("embed:latest") == ("embed:latest", None)
    finally:
        utils._available_models.cache_clear()


def test_empty_optional_directory_keeps_documents_from_other_sources(tmp_path, monkeypatch):
    general = tmp_path / "knowledge"
    optional = tmp_path / "personal"
    general.mkdir()
    optional.mkdir()
    monkeypatch.setattr(main.config, "GENERAL_KNOWLEDGE_DIR", general)
    monkeypatch.setattr(main.config, "PERSONAL_CONTEXT_DIR", optional)

    def reader(input_dir, recursive):
        if input_dir == str(optional):
            raise ValueError(f"No files found in {input_dir}.")
        return SimpleNamespace(load_data=lambda: ["document"])

    assert main._read_documents(reader) == ["document"]

    def invalid(**kwargs):
        raise ValueError("invalid path")

    with pytest.raises(ValueError, match="invalid"):
        main._read_documents(invalid)
