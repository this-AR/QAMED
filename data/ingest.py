"""
QAMed — PDF Ingestion Pipeline (Hierarchical v2)

Loads a medical PDF, extracts TOC and structure using Docling,
chunks at the paragraph level (tracking leaf offset), stores parent
sections in SQLite, and uploads paragraph chunks to Qdrant Cloud.

Usage:
    python -m data.ingest --pdf path/to/book.pdf [--clean] [--force]
"""

import argparse
import ctypes
import os
import re
import tempfile
import uuid
import hashlib
import json
import threading
import time as _time
import concurrent.futures
from collections import Counter
from tqdm import tqdm
from tenacity import retry, stop_after_attempt, wait_exponential
from groq import Groq
import google.generativeai as genai

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
import pysbd
from langchain_text_splitters import RecursiveCharacterTextSplitter
from docling.chunking import HybridChunker
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.datamodel.base_models import InputFormat
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
from docling_core.types.doc import DocItemLabel, GroupItem, ListGroup, SectionHeaderItem, TableData
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, FilterSelector, Filter, FieldCondition, MatchValue
from langchain_core.documents import Document

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    QDRANT_URL,
    QDRANT_API_KEY,
    COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    PARAGRAPH_CHUNK_TOKENS,
    CHUNK_OVERLAP_TOKENS,
    DOC_STORE_PATH,
    CONTEXT_API_KEYS,
    CONTEXT_WORKERS,
)
from data.doc_store import DocumentStore
from services.retrieval import token_length
from services.cache import clear_cache

SENTENCE_SEGMENTER = pysbd.Segmenter(language="en", clean=False)

# 🔥 Page offset (VERY IMPORTANT)
PAGE_OFFSET = 15  # Book page 1 = PDF page 16

# Chapter mapping (PDF pages)
CHAPTER_MAP = {
    (16, 24): "Introduction and Overview of the Abdomen",
    (25, 38): "Osteology of the Abdomen",
    (39, 60): "Anterior Abdominal Wall",
    (61, 73): "Inguinal Region/Groin",
    (74, 88): "Male External Genital Organs",
    (89, 107): "Abdominal Cavity and Peritoneum",
    (108, 123): "Abdominal Part of Esophagus, Stomach, and Spleen",
    (124, 140): "Liver and Extrahepatic Biliary Apparatus",
    (141, 158): "Duodenum, Pancreas, and Portal Vein",
    (159, 179): "Small and Large Intestines",
    (180, 199): "Kidneys, Ureters, and Suprarenal Glands",
    (200, 216): "Posterior Abdominal Wall and Associated Structures",
    (217, 226): "Pelvis",
    (227, 239): "Pelvic Walls and Associated Soft Tissue Structures",
    (240, 252): "Perineum",
    (253, 265): "Urinary Bladder and Urethra",
    (266, 274): "Male Genital Organs",
    (275, 293): "Female Genital Organs",
    (294, 305): "Rectum and Anal Canal",
    (306, 313): "Introduction to the Lower Limb",
    (314, 342): "Bones of the Lower Limb",
    (343, 358): "Front of the Thigh",
    (359, 367): "Medial Side of the Thigh",
    (368, 378): "Gluteal Region",
    (379, 391): "Back of the Thigh and Popliteal Fossa",
    (392, 400): "Hip Joint",
    (401, 414): "Front of the Leg and Dorsum of the Foot",
    (415, 421): "Lateral and Medial Sides of the Leg",
    (422, 434): "Back of the Leg",
    (435, 446): "Sole of the Foot",
    (447, 453): "Arches of the Foot",
    (454, 472): "Joints of the Lower Limb",
    (473, 481): "Venous and Lymphatic Drainage of the Lower Limb",
    (482, 493): "Innervation of the Lower Limb",
}


# Heading levels by (font, RGB colour). Docling puts every heading on one level, so
# "BOUNDARIES" would not say of what. Styles not listed here (clinical boxes, N.B.)
# go under the nearest heading.
_WHITE, _NAVY, _BLUE = (255, 255, 255), (40, 42, 115), (0, 137, 207)
HEADING_LEVELS = {
    ("LucidaBright-Demi", _NAVY): 1,           # chapter title
    ("MyriadPro-BoldCond", _WHITE): 1,         # chapter title
    ("MyriadPro-BoldIt", _WHITE): 1,           # Golden Facts to Remember
    ("CenturyGothic-Bold", (0, 110, 58)): 1,   # Clinical Case Study
    ("HelveticaNeueLTStd-BdCn", _WHITE): 1,    # LIVER
    ("HelveticaNeueLTStd-BdCn", _NAVY): 2,     # INGUINAL CANAL
    ("HelveticaNeueLTStd-BdCn", _BLUE): 3,     # BOUNDARIES (level 4 if not in capitals)
    ("Minion-Bold", _BLUE): 5,                 # Deep Inguinal Ring
    ("Minion-BoldItalic", _BLUE): 6,           # Pedicles
}
LOWEST_HEADING_LEVEL = 7


def get_chapter_by_page(pdf_page):
    for (start, end), title in CHAPTER_MAP.items():
        if start <= pdf_page <= end:
            return title
    return "Unknown Chapter"

# ── Contextual Micro-Headers (v2.5 — Multi-Provider) ─────────────────────────
CONTEXT_PROMPT_TEMPLATE = (
    "You are an expert medical librarian. Below is a section from a medical textbook, "
    "followed by a specific chunk extracted from that section.\n\n"
    "<document>\n{parent_text}\n</document>\n\n"
    "<chunk>\n{chunk_text}\n</chunk>\n\n"
    "Analyze the chunk in the context of the document and extract metadata as a JSON object.\n"
    "Return ONLY a valid JSON object matching this exact schema:\n"
    "{{\n"
    '  "summary": "Concise 1-2 sentence situating summary providing anatomical/clinical context for the chunk so it can be understood in isolation.",\n'
    '  "breadcrumbs": "The full hierarchical path, e.g. [Abdomen > Anterior Abdominal Wall > Inguinal Canal].",\n'
    '  "semantic_label": "One of: @definition, @procedure, @clinical_correlation, @embryology, @anatomy_structure, @table.",\n'
    '  "clinical_category": "The broad clinical topic, e.g. surgical pathology, diagnostic imaging, pharmacotherapy, regional anatomy.",\n'
    '  "prerequisite_concepts": ["List", "of", "foundational", "concepts", "needed", "to", "understand", "this", "chunk"],\n'
    '  "demographic": "Target demographic, e.g. neonatal, pediatric, adult_general."\n'
    "}}\n"
)


class APIKeyRotator:
    """Round-robin across multiple LLM API keys with RPM-aware delays."""

    # RPM limits per provider (requests per minute)
    RPM = {"groq": 30, "gemini": 15}

    def __init__(self, keys_csv: str):
        self.providers = []
        for entry in keys_csv.split(","):
            entry = entry.strip()
            if not entry or ":" not in entry:
                continue
            provider, key = entry.split(":", 1)
            self.providers.append((provider.lower().strip(), key.strip()))
        self.index = 0
        self.lock = threading.Lock()
        # Per-key request timestamps for RPM tracking
        self._timestamps: dict[int, list[float]] = {i: [] for i in range(len(self.providers))}

    def _wait_for_rpm(self, key_idx: int) -> None:
        """Block if this key has hit its RPM limit in the last 60 seconds."""
        provider = self.providers[key_idx][0]
        rpm_limit = self.RPM.get(provider, 30)
        now = _time.time()
        # Prune timestamps older than 60s
        self._timestamps[key_idx] = [t for t in self._timestamps[key_idx] if now - t < 60]
        if len(self._timestamps[key_idx]) >= rpm_limit:
            wait = 60 - (now - self._timestamps[key_idx][0]) + 0.5
            if wait > 0:
                _time.sleep(wait)
        self._timestamps[key_idx].append(_time.time())

    def _next_key(self) -> tuple[int, str, str]:
        with self.lock:
            idx = self.index % len(self.providers)
            self.index += 1
        provider, key = self.providers[idx]
        return idx, provider, key

    def smoke_test(self) -> list[tuple[str, str, bool]]:
        """Test each key with a trivial request. Returns [(provider, key_suffix, ok)]."""
        results = []
        for i, (provider, key) in enumerate(self.providers):
            key_suffix = f"...{key[-6:]}"
            try:
                if provider == "groq":
                    client = Groq(api_key=key)
                    client.chat.completions.create(
                        model="openai/gpt-oss-20b",
                        messages=[{"role": "user", "content": "Say OK"}],
                        max_tokens=5,
                    )
                elif provider == "gemini":
                    genai.configure(api_key=key)
                    model = genai.GenerativeModel("gemini-3.1-flash-lite")
                    model.generate_content("Say OK")
                results.append((provider, key_suffix, True))
                print(f"  [OK] {provider} key {key_suffix} - OK")
            except Exception as e:
                results.append((provider, key_suffix, False))
                print(f"  [FAIL] {provider} key {key_suffix} - FAILED: {e}")
        return results

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=15))
    def _call_groq(self, key: str, prompt: str) -> str:
        client = Groq(api_key=key)
        resp = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            response_format={"type": "json_object"},
            max_tokens=1024,  # headroom: reasoning models spend tokens before answering
        )
        return resp.choices[0].message.content.strip()

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=15))
    def _call_gemini(self, key: str, prompt: str) -> str:
        genai.configure(api_key=key)
        model = genai.GenerativeModel("gemini-3.1-flash-lite", generation_config={"response_mime_type": "application/json"})
        resp = model.generate_content(prompt)
        return resp.text.strip()

    def generate(self, prompt: str) -> str:
        """Try providers in round-robin until one succeeds."""
        attempts = len(self.providers)
        for _ in range(attempts):
            idx, provider, key = self._next_key()
            try:
                self._wait_for_rpm(idx)
                if provider == "groq":
                    return self._call_groq(key, prompt)
                elif provider == "gemini":
                    return self._call_gemini(key, prompt)
            except Exception:
                continue  # Skip to next key on any error
        return ""  # All keys exhausted — chunk stays unenriched


# Global rotator instance (initialized lazily)
_rotator: APIKeyRotator | None = None

def get_rotator() -> APIKeyRotator | None:
    global _rotator
    if _rotator is None and CONTEXT_API_KEYS:
        _rotator = APIKeyRotator(CONTEXT_API_KEYS)
    return _rotator


def generate_chunk_context(parent_text: str, chunk_text: str) -> dict:
    """Generate a situating summary and metadata for a chunk using multi-key rotation."""
    rotator = get_rotator()
    if not rotator:
        return {}
    prompt = CONTEXT_PROMPT_TEMPLATE.format(
        parent_text=parent_text[:3000],  # Truncate parent to avoid token limits
        chunk_text=chunk_text
    )
    raw_response = rotator.generate(prompt)
    if not raw_response:
        return {}
    
    try:
        # Strip potential markdown formatting if the model still wrapped it
        cleaned = raw_response.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        return json.loads(cleaned.strip())
    except json.JSONDecodeError:
        print(f"Failed to parse JSON context for chunk. Raw: {raw_response[:100]}")
        return {}


def make_chunk_id(book_name: str, section: str, chunk_index: int, text: str) -> str:
    raw = f"{book_name}|{section}|{chunk_index}|{hashlib.sha256(text.encode()).hexdigest()[:8]}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]

def make_parent_id(book_name: str, chapter: str, section_heading: str) -> str:
    raw = f"{book_name}|{chapter}|{section_heading}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def detect_labels(text: str) -> list:
    labels = []
    t = text.lower()

    if "is defined as" in t or "refers to" in t or "means" in t:
        labels.append("@definition")
    if "symptoms include" in t or "signs are" in t or "manifestations" in t:
        labels.append("@symptoms")
    if "diagnosis is based on" in t or "diagnosed by" in t or "investigations include" in t:
        labels.append("@diagnosis")
    if "treatment includes" in t or "managed by" in t or "therapy" in t:
        labels.append("@treatment")
    if "relations include" in t or "borders are" in t:
        labels.append("@anatomy_structure")
    if "supplied by" in t or "innervated by" in t:
        labels.append("@supply")

    return labels if labels else ["@general"]


def segment_text_with_pysbd(text: str) -> str:
    if not text:
        return ""
    sentences = SENTENCE_SEGMENTER.segment(text)
    return "\n".join(s.strip() for s in sentences if s and s.strip())

class ChunkData:
    def __init__(self, text, offset):
        self.text = text
        self.offset = offset

def split_with_offset_tracking(text: str, target: int, overlap: int, base_offset: int) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=target,
        chunk_overlap=overlap,
        length_function=token_length,
    )
    pieces = splitter.split_text(text)
    
    chunks = []
    search_start = 0
    for piece in pieces:
        # Match piece exactly to find its offset within the text
        # Using a prefix search to be robust against slight splitter normalizations
        prefix = piece[:80]
        idx = text.find(prefix, search_start)
        if idx == -1:
            idx = search_start  # fallback
        
        chunks.append(ChunkData(piece, base_offset + idx))
        # advance search start, allowing for overlap
        search_start = max(0, idx + len(piece) - (overlap * 5))
        
    return chunks

def extract_pages(doc) -> set:
    metadata = doc.metadata
    dl_meta = metadata.get("dl_meta", {})
    doc_items = dl_meta.get("doc_items", [])
    pages = set()
    for item in doc_items:
        prov_list = item.get("prov", [])
        for prov in prov_list:
            p = prov.get("page_no")
            if p is not None:
                pages.add(p)
    return pages

def extract_book_page(doc) -> int:
    # A robust extraction would use regex on header/footer, but for now we fallback
    # to pdf_page if not implemented, or use the first page found in docling prov.
    pages = extract_pages(doc)
    if pages:
        return sorted(list(pages))[0]
    return doc.metadata.get("page", 1)

def doc_heading(doc, chapter: str) -> str | None:
    """Heading path without the chapter title, e.g. "INGUINAL CANAL > BOUNDARIES"."""
    headings = doc.metadata.get("dl_meta", {}).get("headings")
    if not headings:
        return None
    # Titles come out as "17 Male Genital Organs" or "Inguinal Reg ion/Groin"
    letters = lambda text: re.sub(r"[^A-Za-z]", "", text)
    if letters(headings[0]) in letters(chapter):
        headings = headings[1:]
    return " > ".join(h.strip() for h in headings) or "Introduction"


def hierarchical_chunk(docs, book_name: str, doc_store: DocumentStore) -> list:
    section = "Unknown Section"
    prev_chapter = parent_id = None
    section_counts = Counter()

    # Group elements into sections
    sections_dict = {}
    
    for doc in docs:
        content = doc.page_content.strip()
        if not content:
            continue
            
        pdf_page = extract_book_page(doc)
        chapter = get_chapter_by_page(pdf_page)

        heading = doc_heading(doc, chapter) or section
        if parent_id is None or heading != section or chapter != prev_chapter:
            section, prev_chapter = heading, chapter

            # The same heading can come back later in a chapter; keep those sections apart
            section_counts[chapter, section] += 1
            n = section_counts[chapter, section]
            parent_id = make_parent_id(book_name, chapter, section if n == 1 else f"{section}#{n}")
            sections_dict[parent_id] = {
                'chapter': chapter,
                'section': section,
                'pages': set(),
                'elements': [],
                'text_blocks': []
            }
            
        sections_dict[parent_id]['elements'].append(doc)
        sections_dict[parent_id]['text_blocks'].append(content)
        sections_dict[parent_id]['pages'].update(extract_pages(doc))
        
    chunked_docs = []
    
    # Process each section
    for parent_id, sec_data in sections_dict.items():
        section_text = "\n\n".join(sec_data['text_blocks'])

        doc_store.store_parent(parent_id, {
            "text": section_text,
            "chapter": sec_data['chapter'],
            "section": sec_data['section'],
            "book_name": book_name,
            "pages": sorted(list(sec_data['pages'])),
            "token_count": token_length(section_text)
        })
        
        # Generate leaf chunks
        chunk_index = 0
        for doc in sec_data['elements']:
            content = doc.page_content.strip()
            label = doc.metadata.get("dl_meta", {}).get("doc_items", [{}])[0].get("label", "")
            
            # Find offset of this element within the section text
            element_offset = section_text.find(content[:80])
            if element_offset == -1: element_offset = 0
            
            content_type = "text"
            is_table = "table" in label or "|" in content[:20]  # simple table detection if label fails
            if is_table:
                content_type = "table"
            elif "figure" in label or "caption" in label:
                content_type = "figure_caption"
                
            pdf_page = extract_book_page(doc)
            book_page = pdf_page - PAGE_OFFSET
            
            if content_type == "table":
                # Tables are indexed as ONE chunk, never split
                chunk_id = make_chunk_id(book_name, parent_id, chunk_index, content)
                chunk_metadata = {
                    "chunk_id": chunk_id,
                    "parent_id": parent_id,
                    "leaf_offset": element_offset,
                    "book_name": book_name,
                    "chapter": sec_data['chapter'],
                    "section": sec_data['section'],
                    "chunk_level": "paragraph",
                    "pdf_page": pdf_page,
                    "book_page": book_page,
                    "labels": detect_labels(content),
                    "content_type": content_type,
                }
                chunked_docs.append(Document(page_content=content, metadata=chunk_metadata))
                chunk_index += 1
            else:
                # Normal text: paragraph-level split with offset tracking
                segmented = segment_text_with_pysbd(content)
                para_chunks = split_with_offset_tracking(
                    segmented, 
                    target=PARAGRAPH_CHUNK_TOKENS, 
                    overlap=CHUNK_OVERLAP_TOKENS, 
                    base_offset=element_offset
                )
                
                for pc in para_chunks:
                    pc_text = pc.text
                    chunk_id = make_chunk_id(book_name, parent_id, chunk_index, pc_text)
                    chunk_metadata = {
                        "chunk_id": chunk_id,
                        "parent_id": parent_id,
                        "leaf_offset": pc.offset,
                        "book_name": book_name,
                        "chapter": sec_data['chapter'],
                        "section": sec_data['section'],
                        "chunk_level": "paragraph",
                        "pdf_page": pdf_page,
                        "book_page": book_page,
                        "labels": detect_labels(pc_text),
                        "content_type": content_type,
                    }
                    chunked_docs.append(Document(page_content=pc_text, metadata=chunk_metadata))
                    chunk_index += 1

    # Label every chunk so search knows which structure "Boundaries" or "It" refers to
    for doc in chunked_docs:
        doc.page_content = f"{doc.metadata['chapter']} > {doc.metadata['section']}\n{doc.page_content}"

    # ── Contextual Enrichment (v2.5 — Multi-Provider) ─────────────────────
    rotator = get_rotator()
    if rotator and rotator.providers:
        print(f"\nSmoke-testing {len(rotator.providers)} API keys...")
        smoke_results = rotator.smoke_test()
        working_keys = sum(1 for _, _, ok in smoke_results if ok)
        if working_keys == 0:
            print("⚠️  No working API keys — skipping contextual enrichment.")
            return chunked_docs
        
        print(f"\n{working_keys}/{len(rotator.providers)} keys working. "
              f"Generating contextual micro-headers for {len(chunked_docs)} chunks...\n")
        
        parent_texts = {pid: "\n\n".join(sec['text_blocks']) for pid, sec in sections_dict.items()}
        
        def enrich_chunk(doc: Document) -> Document:
            # Tables don't need semantic contextualization, skip to save tokens
            if doc.metadata.get("content_type") == "table":
                return doc
                
            parent_id = doc.metadata.get("parent_id")
            parent_text = parent_texts.get(parent_id, "")
            if parent_text and len(doc.page_content.strip()) > 50:
                try:
                    context = generate_chunk_context(parent_text, doc.page_content)
                    if context and isinstance(context, dict):
                        breadcrumbs = context.get("breadcrumbs", "")
                        if isinstance(breadcrumbs, list):
                            breadcrumbs = " > ".join(map(str, breadcrumbs))
                        summary = context.get("summary", "")
                        
                        # Prepend hierarchical breadcrumbs and summary to content
                        prefix = ""
                        if breadcrumbs:
                            prefix += f"{breadcrumbs}\n"
                        if summary:
                            prefix += f"Context: {summary}\n"
                            
                        if prefix:
                            doc.page_content = f"{prefix}\n{doc.page_content}"
                            
                        # Add structured medical tags to Qdrant metadata payload
                        if "semantic_label" in context:
                            doc.metadata["semantic_label"] = context["semantic_label"]
                        if "clinical_category" in context:
                            doc.metadata["clinical_category"] = context["clinical_category"]
                        if "prerequisite_concepts" in context:
                            doc.metadata["prerequisite_concepts"] = context["prerequisite_concepts"]
                        if "demographic" in context:
                            doc.metadata["demographic"] = context["demographic"]
                            
                except Exception as e:
                    pass  # Fallback to unenriched chunk on persistent failure
            return doc
            
        with concurrent.futures.ThreadPoolExecutor(max_workers=CONTEXT_WORKERS) as executor:
            enriched_docs = list(tqdm(
                executor.map(enrich_chunk, chunked_docs),
                total=len(chunked_docs),
                desc="Contextualizing"
            ))
        return enriched_docs
    else:
        print("No CONTEXT_API_KEYS configured — skipping contextual enrichment.")
        return chunked_docs

def ensure_collection(client, collection_name, vector_size):
    existing = {c.name for c in client.get_collections().collections}
    if collection_name not in existing:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        
    try:
        client.create_payload_index(
            collection_name=collection_name,
            field_name="metadata.book_name",  # LangChain nests metadata in the payload
            field_schema="keyword"
        )
    except Exception:
        pass

def reingest_book(qdrant_client, collection_name, book_name, doc_store):
    """Delete all existing chunks for this book before inserting fresh."""
    print(f"Deleting existing Qdrant points for book: {book_name}")
    # Not caught: carrying on after a failed delete would leave duplicate chunks
    qdrant_client.delete(
        collection_name=collection_name,
        points_selector=FilterSelector(
            filter=Filter(must=[
                FieldCondition(key="metadata.book_name", match=MatchValue(value=book_name))
            ])
        )
    )

    print(f"Clearing existing doc store entries for book: {book_name}")
    doc_store.clear_book(book_name)

def clean_all(qdrant_client, collection_name, doc_store):
    """Delete entire collection and clear doc store."""
    print(f"Deleting entire Qdrant collection: {collection_name}")
    try:
        qdrant_client.delete_collection(collection_name=collection_name)
    except Exception as e:
        print(f"Collection might not exist yet: {e}")
        
    print("Clearing doc store...")
    doc_store.clear()


def zero_page_origin(src: str, dest: str) -> None:
    """Copy a PDF, moving every page's origin to (0, 0) and turning sideways pages upright.

    Docling's PyPdfium backend ignores the page box origin. This book's pages start
    at (21, 21), so text was read 1-2 lines away from the layout: headings became
    body sentences and the real headings landed in the previous section.
    It ignores page rotation too, which garbled the tables printed sideways.
    """
    pdf = pdfium.PdfDocument(src)
    for page in pdf:
        left, bottom, right, top = page.get_cropbox()
        width, height = right - left, top - bottom
        shift = pdfium_c.FS_MATRIX(1, 0, 0, 1, -left, -bottom)
        if page.get_rotation() == 90:
            shift = pdfium_c.FS_MATRIX(0, -1, 1, 0, -bottom, right)
            width, height = height, width
        elif page.get_rotation() == 270:
            shift = pdfium_c.FS_MATRIX(0, 1, -1, 0, top, -left)
            width, height = height, width
        page.set_rotation(0)
        if not pdfium_c.FPDFPage_TransFormWithClip(page, shift, pdfium_c.FS_RECTF(0, height, width, 0)):
            raise RuntimeError("Could not move the page origin")
        page.set_mediabox(0, 0, width, height)
        page.set_cropbox(0, 0, width, height)
    pdf.save(dest)
    pdf.close()


def heading_level(textpage, bbox, text: str) -> int:
    """Level of a heading, from the font and colour of its first character."""
    # Aim at the first line; it may be centred, so allow the full width
    index = textpage.get_index(bbox.l + 2, bbox.t - 6, bbox.r - bbox.l, 5)
    if index is None:
        return LOWEST_HEADING_LEVEL
    name = ctypes.create_string_buffer(200)
    pdfium_c.FPDFText_GetFontInfo(textpage, index, name, 200, ctypes.c_int())
    rgba = [ctypes.c_uint() for _ in range(4)]
    pdfium_c.FPDFText_GetFillColor(textpage, index, *rgba)
    style = (name.value.decode(errors="ignore").split("+")[-1], tuple(c.value for c in rgba[:3]))
    level = HEADING_LEVELS.get(style, LOWEST_HEADING_LEVEL)
    return 4 if level == 3 and not text.split("(")[0].isupper() else level


def split_interrupted_lists(dl_doc) -> None:
    """Put list items back below a "Roof: ... Floor: ..." block that interrupts their list.

    Docling keeps adding to the list it started before the block, so the items that
    belong under "Floor:" came out above it, as part of the posterior wall.
    """
    position = lambda ref: int(ref.cref.split("/")[-1])  # texts are numbered in reading order
    texts = lambda group: [ref for ref in group.children if ref.cref.startswith("#/texts/")]
    current = None
    i = 0
    while i < len(dl_doc.body.children):  # grows while lists are split
        node = dl_doc.body.children[i].resolve(dl_doc)
        i += 1
        if isinstance(node, ListGroup):
            current = node
        elif current and isinstance(node, GroupItem) and texts(node):
            late = [ref for ref in texts(current) if position(ref) > position(texts(node)[0])]
            if late:
                rest = dl_doc.insert_list_group(sibling=node, name="list", after=True)
                current.children = [ref for ref in current.children if ref not in late]
                rest.children = late
                for ref in late:
                    ref.resolve(dl_doc).parent = rest.get_ref()


def reread_table(dl_doc, table, textpage, page_height: float) -> int:
    """Re-read each cell with a little margin; Docling's boxes clip words ("cana").

    If the words still don't match the page, the grid is wrong (it once gave the greater
    trochanter another bone's age), so the printed text replaces it. Returns how many differ.
    """
    def read(bbox, dx=0, dy=0):
        box = bbox.to_bottom_left_origin(page_height)
        text = textpage.get_text_bounded(box.l - dx, box.b - dy, box.r + dx, box.t + dy)
        return re.sub(r"[\x00-\x09\x0b-\x1f]", " ", text)  # bullets come out as \x02

    words = lambda text: Counter(re.findall(r"[a-z]+", text.lower()))
    found = Counter()
    for cell in table.data.table_cells:
        if cell.bbox:
            cell.text = " ".join(read(cell.bbox, 4, 1).split())
            found += words(cell.text)
    printed = read(table.prov[0].bbox)
    differing = ((words(printed) - found) + (found - words(printed))).total()
    if differing > 3:  # up to 3 are stray letters from a neighbouring cell
        text = "\n".join(" ".join(line.split()) for line in printed.splitlines() if line.strip())
        dl_doc.insert_text(sibling=table, label=DocItemLabel.TEXT, text=text, prov=table.prov[0], after=True)
        table.data = TableData()  # keeps the caption
    return differing


def load_pdf(pdf_path: str, chapters: list[tuple[int, int]]) -> list:
    """Parse the chapters (page ranges) with Docling and return its layout-aware chunks."""
    # Accelerated processing for large medical PDFs
    pipeline_options = PdfPipelineOptions()
    pipeline_options.accelerator_options.num_threads = 1
    # PyPdfium returns whole lines, so matching them to cells put "Present Absent" in one column
    pipeline_options.table_structure_options.do_cell_matching = False
    
    converter = DocumentConverter(
        allowed_formats=[InputFormat.PDF],
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options,
                backend=PyPdfiumDocumentBackend
            )
        }
    )
    chunker = HybridChunker()
    docs = []

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        fixed_pdf = os.path.join(tmp, os.path.basename(pdf_path))
        zero_page_origin(pdf_path, fixed_pdf)
        pdf = pdfium.PdfDocument(fixed_pdf)

        # One chapter at a time, so headings never carry over into the next chapter
        for page_range in chapters:
            print(f"  pages {page_range[0]}-{page_range[1]}", flush=True)
            dl_doc = converter.convert(fixed_pdf, page_range=page_range).document
            split_interrupted_lists(dl_doc)
            for item in dl_doc.texts:
                if isinstance(item, SectionHeaderItem) and item.prov:
                    page = pdf[item.prov[0].page_no - 1]
                    bbox = item.prov[0].bbox.to_bottom_left_origin(page.get_height())
                    item.level = heading_level(page.get_textpage(), bbox, item.text)
            for table in dl_doc.tables:
                page_no = table.prov[0].page_no
                page = pdf[page_no - 1]
                if differing := reread_table(dl_doc, table, page.get_textpage(), page.get_height()):
                    print(f"  check the table on PDF page {page_no}: {differing} words differ", flush=True)
            docs += [
                Document(page_content=chunk.text, metadata={"dl_meta": chunk.meta.export_json_dict()})
                for chunk in chunker.chunk(dl_doc)
            ]
        pdf.close()
    return docs


def parse_args():
    parser = argparse.ArgumentParser(description="Ingest a PDF into Qdrant Cloud.")
    parser.add_argument("--pdf", required=True, help="Path to the medical PDF")
    parser.add_argument("--collection", default=COLLECTION_NAME)
    parser.add_argument("--clean", action="store_true", help="Delete collection and doc store before ingestion")
    parser.add_argument("--force", action="store_true", help="Delete existing chunks for this book before insertion")
    return parser.parse_args()


def main():
    args = parse_args()

    if not QDRANT_URL or not QDRANT_API_KEY:
        raise ValueError("Missing QDRANT_URL or QDRANT_API_KEY in .env")

    print("Connecting to Qdrant...")
    qdrant_client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=60)
    
    doc_store = DocumentStore(DOC_STORE_PATH)

    if args.clean:
        clean_all(qdrant_client, args.collection, doc_store)
        
    ensure_collection(qdrant_client, args.collection, vector_size=768)

    book_name = os.path.basename(args.pdf)

    embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

    # Pages outside the chapters (front matter, MCQs, index) are noise in search results
    print(f"Extracting {len(CHAPTER_MAP)} chapters (from CHAPTER_MAP) with Docling...")
    docs = load_pdf(args.pdf, list(CHAPTER_MAP))

    # Delete only after the slow, crash-prone parse, so a failure leaves the live book intact
    if args.force:
        reingest_book(qdrant_client, args.collection, book_name, doc_store)

    print("Chunking hierarchically...")
    chunks = hierarchical_chunk(docs, book_name, doc_store)

    print(f"Generated {len(chunks)} paragraph chunks. Uploading to Qdrant...")

    vectorstore = QdrantVectorStore(
        client=qdrant_client,
        collection_name=args.collection,
        embedding=embedding_model,
    )
    
    # Use deterministic chunk_id for UUIDs
    ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, doc.metadata["chunk_id"])) for doc in chunks]
    vectorstore.add_documents(chunks, ids=ids)

    print(f"[OK] Successfully added {len(chunks)} chunks to '{args.collection}'")

    # Cached answers were built from the old chunks
    clear_cache(qdrant_client)


if __name__ == "__main__":
    main()
