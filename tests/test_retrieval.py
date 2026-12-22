"""retrieve() pipeline and truncate_parent, using fakes (no Qdrant/models needed)."""
import pytest
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document

from data.doc_store import DocumentStore
from services import retrieval
from services.retrieval import retrieve, truncate_parent, token_length


def _doc(cid, text):
    return Document(page_content=text, metadata={"chunk_id": cid, "parent_id": f"p_{cid}", "leaf_offset": 0})


class FakeVectorstore:
    def __init__(self, docs):
        self.docs = docs
        self.queries = []

    def similarity_search(self, query, k):
        self.queries.append(query)
        return self.docs[:k]


class FakeReranker:
    def predict(self, pairs):
        return [len(text) for _, text in pairs]  # longer text ranks higher


def _setup(tmp_path):
    dense = [_doc("d1", "inguinal canal dense hit")]
    corpus = [_doc("b1", "spermatic cord passes through the inguinal canal"), _doc("x", "kidney"), _doc("y", "liver")]
    bm25 = BM25Okapi([d.page_content.lower().split() for d in corpus])
    store = DocumentStore(str(tmp_path / "r.db"))
    for d in dense + corpus:
        store.store_parent(d.metadata["parent_id"], {"text": f"parent of {d.page_content}", "book_name": "B", "token_count": 5})
    return FakeVectorstore(dense), bm25, corpus, store


def test_retrieve_hybrid_includes_bm25_hits(tmp_path):
    vs, bm25, corpus, store = _setup(tmp_path)
    top, parents = retrieve("spermatic cord", vs, FakeReranker(), store, bm25, corpus, hybrid=True)
    ids = [d.metadata["chunk_id"] for d in top]
    assert ids[0] == "b1" and "d1" in ids
    assert parents[0]["text"] == "parent of spermatic cord passes through the inguinal canal"


def test_retrieve_dense_only_skips_bm25(tmp_path):
    vs, bm25, corpus, store = _setup(tmp_path)
    top, parents = retrieve("spermatic cord", vs, FakeReranker(), store, bm25, corpus, hybrid=False)
    assert [d.metadata["chunk_id"] for d in top] == ["d1"]
    assert vs.queries == ["query: spermatic cord"]


def test_truncate_parent_keeps_leaf_when_trimming():
    """Trimming must alternate toward the leaf, not always cut the same side through it."""
    before = " ".join(f"Filler sentence number {i} about the abdominal wall." for i in range(6))
    leaf = "The deep inguinal ring lies above the midpoint of the inguinal ligament."
    after = " ".join(f"Trailing sentence number {i} about the thigh." for i in range(6))
    parent = f"{before} {leaf} {after}"
    truncated = truncate_parent(parent, parent.find(leaf), len(leaf), max_tokens=token_length(leaf) + 4)
    assert leaf in truncated


def test_bm25_tokenizer_ignores_punctuation():
    from services.retrieval import bm25_search, bm25_tokenize
    corpus = [_doc("a", "Contents of the canal, in males."), _doc("b", "kidney"), _doc("c", "liver")]
    bm25 = BM25Okapi([bm25_tokenize(d.page_content) for d in corpus])
    assert [d.metadata["chunk_id"] for d in bm25_search("canal?", bm25, corpus)] == ["a"]


def test_build_bm25_index_pages_through_scroll():
    from types import SimpleNamespace
    from services.retrieval import build_bm25_index

    class FakeClient:
        def scroll(self, collection_name, limit, offset=None, with_payload=True, with_vectors=False):
            page = lambda i: SimpleNamespace(payload={"page_content": f"chunk {i}", "metadata": {"chunk_id": str(i)}})
            return ([page(1), page(2)], "next") if offset is None else ([page(3)], None)

    _, corpus = build_bm25_index(FakeClient(), "c")
    assert [d.page_content for d in corpus] == ["chunk 1", "chunk 2", "chunk 3"]


def test_retrieve_returns_nothing_when_best_score_is_too_low(tmp_path):
    vs, bm25, corpus, store = _setup(tmp_path)

    class LowReranker:
        def predict(self, pairs):
            return [-9.0] * len(pairs)

    assert retrieve("football world cup", vs, LowReranker(), store, bm25, corpus, hybrid=True) == ([], [])


def test_citation_numbers_match_displayed_sources(tmp_path):
    """Two chunks of one section are one source, numbered the same in the prompt and the UI."""
    from services.llm import build_prompt
    from services.retrieval import expand_to_parents
    from ui.components import format_sources

    store = DocumentStore(str(tmp_path / "c.db"))
    for pid, section, pages in (("a", "Contents", [64, 65]), ("b", "Femoral Sheath", [62])):
        store.store_parent(pid, {"text": f"text {pid}", "book_name": "B", "chapter": "Groin",
                                 "section": section, "pages": pages, "token_count": 5})
    leaf = lambda pid, page: Document(page_content="leaf", metadata={
        "parent_id": pid, "pdf_page": page, "book_page": page - 15, "chapter": "Groin", "section": "Lost"})
    sources = expand_to_parents([leaf("a", 64), leaf("a", 65), leaf("b", 62), leaf("gone", 70)], store)

    _, prompt, _ = build_prompt("q", sources, "v3")
    shown = format_sources(sources)
    assert "[1] (Groin > Contents) text a" in prompt and "**[1] Groin › Contents** (pp. 49–50)" in shown
    assert "[2] (Groin > Femoral Sheath) text b" in prompt and "**[2] Groin › Femoral Sheath** (p. 47)" in shown
    assert "[3] (Groin > Lost) leaf" in prompt and "**[3] Groin › Lost** (p. 55)" in shown  # parent missing from store


def test_doc_store_comes_from_the_dataset_when_configured(tmp_path, monkeypatch):
    path = str(tmp_path / "remote.db")
    DocumentStore(path).store_parent("p1", {"book_name": "b", "text": "canal"})
    asked = []
    monkeypatch.setattr(retrieval, "DOC_STORE_REPO", "me/books")
    monkeypatch.setattr(retrieval, "COLLECTION_NAME", "docs_v3")
    monkeypatch.setattr(retrieval, "hf_hub_download", lambda *a, **kw: asked.append((a, kw)) or path)
    assert retrieval.open_doc_store().get_parent("p1")["text"] == "canal"
    assert asked == [(("me/books", "docs_v3.db"), {"repo_type": "dataset"})]


def test_missing_doc_store_stops_the_app_instead_of_creating_an_empty_one(tmp_path, monkeypatch):
    missing = tmp_path / "none.db"
    monkeypatch.setattr(retrieval, "DOC_STORE_REPO", None)
    monkeypatch.setattr(retrieval, "DOC_STORE_PATH", str(missing))
    with pytest.raises(ValueError, match="DOC_STORE_REPO"):
        retrieval.open_doc_store()
    assert not missing.exists()
