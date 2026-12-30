"""Rebuilding the document index replaces it.

The collection only ever gained rows: a rebuild added every document again, and
a deleted document stayed searchable. Staleness was judged by the age of a
*directory*, which overwriting the files inside it does not change, so once a
document was newer than the first build, every start rebuilt the index.
"""

import os

os.environ.setdefault("KAIA_CAPABILITY_TOKEN_SECRET", "ci-test-secret")

import pytest

pytest.importorskip("llama_index.core")
pytest.importorskip("llama_index.vector_stores.chroma")
chromadb = pytest.importorskip("chromadb")


@pytest.fixture
def rag(tmp_path, monkeypatch):
    import config
    import main
    from llama_index.core import MockEmbedding, Settings
    from llama_index.vector_stores.chroma import ChromaVectorStore

    docs = tmp_path / "docs"
    docs.mkdir()
    monkeypatch.setattr(config, "GENERAL_KNOWLEDGE_DIR", docs)
    monkeypatch.setattr(config, "PERSONAL_CONTEXT_DIR", tmp_path / "absent")
    monkeypatch.setattr(config, "LLAMA_INDEX_METADATA_PATH", str(tmp_path / "meta"))
    before = Settings._embed_model
    Settings.embed_model = MockEmbedding(embed_dim=4)
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"),
                                       settings=chromadb.Settings(anonymized_telemetry=False))
    store = ChromaVectorStore(chroma_collection=client.get_or_create_collection("kaia-test"))
    yield main, docs, store
    Settings._embed_model = before


def _texts(store):
    return sorted(store.client.get()["documents"])


def test_a_rebuild_replaces_and_a_deleted_document_is_gone(rag):
    main, docs, store = rag
    (docs / "a.txt").write_text("alpha")
    (docs / "b.txt").write_text("beta")
    assert main.build_or_load_index(store) is not None
    assert _texts(store) == ["alpha", "beta"]
    assert main.build_or_load_index(store, force_rebuild=True) is not None
    assert _texts(store) == ["alpha", "beta"]
    (docs / "b.txt").unlink()
    (docs / "a.txt").write_text("alpha, revised")
    assert main.build_or_load_index(store) is not None
    assert _texts(store) == ["alpha, revised"]


def test_an_unchanged_library_is_loaded_not_rebuilt(rag, monkeypatch):
    main, docs, store = rag
    (docs / "a.txt").write_text("alpha")
    main.build_or_load_index(store)
    (docs / "a.txt").write_text("omega")
    main.build_or_load_index(store)                 # one rebuild for one change ...
    monkeypatch.setattr(main, "_build_index", lambda *a: pytest.fail("rebuilt an up-to-date index"))
    assert main.build_or_load_index(store) is not None      # ... and none after it
    assert _texts(store) == ["omega"]


def test_a_failed_rebuild_leaves_the_old_index_alone(rag, monkeypatch):
    main, docs, store = rag
    (docs / "a.txt").write_text("alpha")
    main.build_or_load_index(store)
    (docs / "b.txt").write_text("beta")
    from llama_index.core import VectorStoreIndex
    real = VectorStoreIndex.from_documents

    def half_way(documents, **kw):
        real(documents[:1], **kw)
        raise ConnectionError("Ollama went away")
    monkeypatch.setattr(VectorStoreIndex, "from_documents", half_way)
    assert main.build_or_load_index(store) is None
    assert _texts(store) == ["alpha"]
    monkeypatch.setattr(VectorStoreIndex, "from_documents", real)
    assert main.build_or_load_index(store) is not None
    assert _texts(store) == ["alpha", "beta"]
