import pytest
import os
import sqlite3
from typing import List

from data.ingest import (
    make_chunk_id,
    make_parent_id,
    detect_labels,
    token_length,
    split_with_offset_tracking,
    ChunkData
)
from data.doc_store import DocumentStore
from services.retrieval import truncate_parent, expand_to_parents
from langchain_core.documents import Document

def test_deterministic_chunk_ids():
    """Same input produces same chunk_id across runs."""
    id1 = make_chunk_id("book.pdf", "Section 1", 0, "Some text")
    id2 = make_chunk_id("book.pdf", "Section 1", 0, "Some text")
    assert id1 == id2
    
    id3 = make_chunk_id("book.pdf", "Section 1", 1, "Some text")
    assert id1 != id3

def test_multi_label_detect_labels():
    """detect_labels returns multiple labels when text matches multiple patterns."""
    text = "Hernia is defined as a protrusion. Treatment includes surgery."
    labels = detect_labels(text)
    assert "@definition" in labels
    assert "@treatment" in labels
    assert "@general" not in labels
    
    # zero keywords
    assert "@general" in detect_labels("The abdomen is a body cavity.")

def test_token_length_function():
    """Token-based length function counts tokens, not characters."""
    text = "This is a short medical sentence."
    # usually 1 char is less than 1 token
    assert token_length(text) > 0
    assert token_length(text) < len(text)

def test_offset_tracking():
    text = "First sentence. Second sentence. Third sentence."
    chunks = split_with_offset_tracking(text, target=10, overlap=2, base_offset=100)
    for chunk in chunks:
        # Check that the chunk text exists in original text at (chunk.offset - base_offset)
        local_offset = chunk.offset - 100
        assert text[local_offset:local_offset + len(chunk.text[:80])] == chunk.text[:80]

def test_doc_store_crud(tmp_path):
    """SQLite doc store stores, retrieves, batch-fetches, and deletes correctly."""
    db_path = str(tmp_path / "test_doc_store.db")
    store = DocumentStore(db_path)
    
    store.store_parent("p1", {
        "text": "Parent 1 text",
        "book_name": "BookA",
        "chapter": "Chap 1",
        "section": "Sec 1",
        "pages": [1, 2],
        "token_count": 10
    })
    
    parent = store.get_parent("p1")
    assert parent is not None
    assert parent["text"] == "Parent 1 text"
    assert parent["pages"] == [1, 2]
    
    # Clear book
    store.clear_book("BookA")
    assert store.get_parent("p1") is None

def test_parent_truncation_uses_stored_offset():
    """Truncation uses leaf_offset from metadata and centers window on it."""
    # Use realistic sentences that pysbd will segment correctly
    parent_text = (
        "The femoral nerve arises from L2 to L4 segments of the lumbar plexus. "
        "It descends through the psoas major muscle and emerges from its lateral border. "
        "The nerve then passes beneath the inguinal ligament to enter the femoral triangle. "
        "In the femoral triangle it divides into anterior and posterior divisions. "
        "The anterior division supplies the sartorius muscle and skin of the anterior thigh. "
        "The posterior division supplies the quadriceps femoris muscle. "
        "The saphenous nerve is the largest cutaneous branch of the femoral nerve. "
        "It accompanies the femoral artery into the adductor canal."
    )
    # Target leaf is in the middle — "The nerve then passes..."
    leaf_text = "The nerve then passes beneath the inguinal ligament to enter the femoral triangle."
    leaf_offset = parent_text.find(leaf_text)
    leaf_length = len(leaf_text)
    assert leaf_offset > 0, "sanity: leaf text must be in parent"
    
    # With a small token budget, the truncated output should contain the leaf text
    truncated = truncate_parent(parent_text, leaf_offset, leaf_length, max_tokens=40)
    assert leaf_text[:30] in truncated or "inguinal ligament" in truncated
    # And it should be shorter than the full text
    assert len(truncated) < len(parent_text)

def test_parent_expansion_deduplicates(tmp_path):
    """expand_to_parents deduplicates when multiple leaves share a parent."""
    db_path = str(tmp_path / "test_doc_store2.db")
    store = DocumentStore(db_path)
    
    store.store_parent("p_shared", {
        "text": "Shared parent text",
        "book_name": "Book",
        "chapter": "C",
        "section": "S",
        "pages": [1],
        "token_count": 10
    })
    
    docs = [
        Document(page_content="leaf1", metadata={"parent_id": "p_shared", "leaf_offset": 0}),
        Document(page_content="leaf2", metadata={"parent_id": "p_shared", "leaf_offset": 5}),
    ]
    
    expanded = expand_to_parents(docs, store, 3000)
    assert len(expanded) == 1
    assert expanded[0]["text"] == "Shared parent text"

def test_parent_expansion_keeps_far_leaf_of_truncated_parent(tmp_path):
    """A second leaf outside the first leaf's truncated window is still passed on."""
    store = DocumentStore(str(tmp_path / "far.db"))
    first = "The deep inguinal ring lies above the midpoint of the inguinal ligament."
    last = "The saphenous nerve accompanies the femoral artery into the adductor canal."
    filler = " ".join(f"Filler sentence number {i} about the abdominal wall." for i in range(60))
    parent = f"{first} {filler} {last}"
    store.store_parent("p_long", {"text": parent, "book_name": "B", "token_count": token_length(parent)})

    docs = [
        Document(page_content=first, metadata={"parent_id": "p_long", "leaf_offset": 0}),
        Document(page_content=last, metadata={"parent_id": "p_long", "leaf_offset": parent.find(last)}),
    ]
    texts = " ".join(p["text"] for p in expand_to_parents(docs, store, max_tokens=60))
    assert first in texts and last in texts

def _docling_doc(text, page, headings):
    return Document(page_content=text, metadata={"dl_meta": {
        "doc_items": [{"label": "text", "prov": [{"page_no": page}]}],
        "headings": headings,
    }})

def test_hierarchical_chunk_groups_by_docling_headings(tmp_path, monkeypatch):
    """Sections come from dl_meta headings; same heading in two chapters stays separate."""
    import data.ingest as ingest
    monkeypatch.setattr(ingest, "get_rotator", lambda: None)
    store = DocumentStore(str(tmp_path / "hc.db"))

    docs = [
        _docling_doc("The anterior wall has nine layers.", 40, ["Anterior Abdominal Wall"]),
        _docling_doc("It passes through the wall.", 41, ["Anterior Abdominal Wall", "Clinical Anatomy"]),
        _docling_doc("Hernia occurs through the canal.", 62, ["Inguinal Canal", "Clinical Anatomy"]),
    ]
    chunks = ingest.hierarchical_chunk(docs, "book.pdf", store)

    assert store.stats()["total_parents"] == 3
    assert chunks[0].page_content == "Anterior Abdominal Wall > Introduction\nThe anterior wall has nine layers."
    by_text = {c.page_content.split("\n", 1)[1]: c.metadata for c in chunks}
    assert by_text["Hernia occurs through the canal."]["chapter"] == "Inguinal Region/Groin"
    assert by_text["It passes through the wall."]["chapter"] == "Anterior Abdominal Wall"
    assert by_text["It passes through the wall."]["parent_id"] != by_text["Hernia occurs through the canal."]["parent_id"]
    # Textbook text is stored verbatim (no coreference rewriting)
    assert "It passes through the wall." in by_text

def test_repeated_headings_stay_separate_and_name_their_topic(tmp_path, monkeypatch):
    """"Boundaries" of two structures in one chapter must not merge into one section."""
    import data.ingest as ingest
    monkeypatch.setattr(ingest, "get_rotator", lambda: None)
    store = DocumentStore(str(tmp_path / "rep.db"))
    box = ["INGUINAL CANAL", "Clinical correlation"]
    docs = [_docling_doc(text, 64, path) for text, path in [
        ("Lacunar ligament.", ["FEMORAL CANAL", "Boundaries"]),
        ("Conjoint tendon.", ["INGUINAL CANAL", "Boundaries"]),
        ("Hernia.", box), ("Cord.", ["INGUINAL CANAL", "Contents"]), ("Hernia.", box),
    ]]
    chunks = ingest.hierarchical_chunk(docs, "book.pdf", store)
    assert [c.metadata["section"] for c in chunks[:2]] == ["FEMORAL CANAL > Boundaries", "INGUINAL CANAL > Boundaries"]
    assert len({c.metadata["parent_id"] for c in chunks}) == len({c.metadata["chunk_id"] for c in chunks}) == 5


def test_reingest_deletes_only_this_books_chunks(tmp_path):
    from langchain_core.embeddings import DeterministicFakeEmbedding
    from langchain_qdrant import QdrantVectorStore
    from qdrant_client import QdrantClient
    from data.ingest import ensure_collection, reingest_book

    client = QdrantClient(":memory:")
    ensure_collection(client, "c", 8)
    vs = QdrantVectorStore(client=client, collection_name="c", embedding=DeterministicFakeEmbedding(size=8))
    vs.add_documents([Document(page_content=b, metadata={"book_name": b}) for b in ("A.pdf", "B.pdf")])
    reingest_book(client, "c", "A.pdf", DocumentStore(str(tmp_path / "r.db")))
    assert [p.payload["page_content"] for p in client.scroll("c")[0]] == ["B.pdf"]


@pytest.mark.parametrize("rotation, size, corner", [
    (0, (200, 300), (50, 100)), (90, (300, 200), (100, 150)), (270, (300, 200), (200, 50)),
])
def test_zero_page_origin_moves_text_with_the_page(tmp_path, rotation, size, corner):
    """Text must sit where a reader sees it, measured from the page corner."""
    import pypdfium2 as pdfium
    import pypdfium2.raw as c
    from data.ingest import zero_page_origin

    src, dest = str(tmp_path / "in.pdf"), str(tmp_path / "out.pdf")
    pdf = pdfium.PdfDocument.new()
    page = pdf.new_page(200, 300)
    text = c.FPDFPageObj_NewTextObj(pdf, b"Helvetica", 12)
    chars = (c.FPDF_WCHAR * 6)(*map(ord, "canal"), 0)
    c.FPDFText_SetText(text, chars)
    c.FPDFPageObj_Transform(text, 1, 0, 0, 1, 71, 121)
    c.FPDFPage_InsertObject(page, text)
    page.set_mediabox(21, 21, 221, 321)
    page.set_rotation(rotation)
    page.gen_content()
    pdf.save(src)

    zero_page_origin(src, dest)
    out = pdfium.PdfDocument(dest)[0]
    assert out.get_mediabox() == (0, 0, *size) and out.get_rotation() == 0
    # The first letter starts at the corner; when sideways, one side of its box is there
    left, bottom, right, top = out.get_textpage().get_charbox(0, loose=True)
    assert left - 5 <= corner[0] <= right + 5 and bottom - 5 <= corner[1] <= top + 5


def test_list_items_stay_below_the_block_that_interrupts_them():
    """The floor's parts must follow "Floor:", not extend the posterior wall's list."""
    from docling_core.types.doc import DocItemLabel, DoclingDocument, GroupLabel
    from data.ingest import split_interrupted_lists

    doc = DoclingDocument(name="canal")
    doc.add_text(DocItemLabel.TEXT, "Posterior wall:")
    walls = doc.add_list_group()
    doc.add_list_item("Conjoint tendon", parent=walls)
    block = doc.add_group(label=GroupLabel.KEY_VALUE_AREA)
    doc.add_text(DocItemLabel.TEXT, "Floor:", parent=block)
    doc.add_list_item("Lacunar ligament", parent=walls)  # what Docling does
    block = doc.add_group(label=GroupLabel.KEY_VALUE_AREA)
    doc.add_text(DocItemLabel.TEXT, "Roof:", parent=block)
    doc.add_list_item("Arched fibres", parent=walls)

    order = lambda: [item.text for item, _ in doc.iterate_items()]
    expected = ["Posterior wall:", "Conjoint tendon", "Floor:", "Lacunar ligament", "Roof:", "Arched fibres"]
    split_interrupted_lists(doc)
    assert order() == expected
    split_interrupted_lists(doc)  # nothing left to move
    assert order() == expected


def test_table_cells_are_read_in_full_or_replaced_by_the_printed_text():
    import pypdfium2 as pdfium
    import pypdfium2.raw as c
    from docling_core.types.doc import BoundingBox, CoordOrigin, DoclingDocument, ProvenanceItem, TableCell, TableData
    from data.ingest import reread_table

    page = pdfium.PdfDocument.new().new_page(200, 300)
    text = c.FPDFPageObj_NewTextObj(page.pdf, b"Helvetica", 12)
    line = "canal of the groin"
    c.FPDFText_SetText(text, (c.FPDF_WCHAR * (len(line) + 1))(*map(ord, line), 0))
    c.FPDFPageObj_Transform(text, 1, 0, 0, 1, 50, 100)
    c.FPDFPage_InsertObject(page, text)
    page.gen_content()
    end = page.get_textpage().get_charbox(len(line) - 1)[2]

    def reread(right):
        box = lambda r: BoundingBox(l=50, t=112, r=r, b=96, coord_origin=CoordOrigin.BOTTOMLEFT)
        cell = TableCell(text="", bbox=box(right), start_row_offset_idx=0, end_row_offset_idx=1,
                         start_col_offset_idx=0, end_col_offset_idx=1)
        doc = DoclingDocument(name="t")
        table = doc.add_table(data=TableData(num_rows=1, num_cols=1, table_cells=[cell]),
                              prov=ProvenanceItem(page_no=1, bbox=box(end + 5), charspan=(0, 0)))
        return reread_table(doc, table, page.get_textpage(), 300), table.data.table_cells, [t.text for t in doc.texts]

    differing, cells, texts = reread(right=end - 3)  # clips the last letter
    assert (differing, cells[0].text, texts) == (0, line, [])
    differing, cells, texts = reread(right=60)  # misses most words
    assert (differing > 3, cells, texts) == (True, [], [line])
