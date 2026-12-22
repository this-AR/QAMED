"""
QAMed — Medical RAG Assistant (Streamlit Entry Point) v1.5

Orchestration layer — all business logic lives in services/, all rendering
helpers live in ui/, configuration in config.py.

v1.5 additions wired here:
  - Two-level cache (exact + semantic) before any pipeline work
  - Output guardrail (hallucination check) after generation
  - Langfuse tracing around all LLM calls
  - Async RAGAS evaluation of a sample of answers (RAGAS_SAMPLE_RATE)
"""

import random
import time
from datetime import datetime, timezone

import streamlit as st
from groq import APIError

from config import (
    COLLECTION_NAME, DEFAULT_PROMPT_VERSION, GROQ_MODEL, GUARDRAIL_MODEL, RAGAS_SAMPLE_RATE, USE_HYBRID_SEARCH,
)
from prompts import PROMPT_TEMPLATES, resolve_prompt_version

from services.llm import (
    build_prompt, extract_subquestions, format_context, stream_groq_answer, with_gemini_fallback,
)
from services.retrieval import load_models_and_clients, retrieve
from services.cache import check_cache, store_in_cache, CacheResult
from services.guardrails import check_hallucination
from services.observability import get_tracer, Timer

from evaluation.ragas_eval import run_eval_async

from ui.components import (
    format_sources,
    render_sources,
    render_rating,
    render_run_history,
    render_cache_badge,
    render_guardrail_badge,
    render_not_covered,
    render_ragas_scores,
)


# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="QAMed — Medical Assistant", layout="wide")
st.title("QAMed — Medical RAG Assistant")
st.caption("Streamed answers grounded in MBBS textbook chunks. A study aid, not medical advice.")

# ── Session State Init ────────────────────────────────────────────────────────
if "ratings" not in st.session_state:
    st.session_state["ratings"] = {}
if "prompt_runs" not in st.session_state:
    st.session_state["prompt_runs"] = []
if "ragas_results" not in st.session_state:
    st.session_state["ragas_results"] = {}
if "active_response" not in st.session_state:
    st.session_state["active_response"] = None

# ── Cached wrapper for model loading (keeps heavy models alive across Streamlit reruns) ──
@st.cache_resource(show_spinner=False)
def _cached_load_models():
    groq_client, *rest = load_models_and_clients()
    return with_gemini_fallback(groq_client), *rest


# ── Load Models on Startup ────────────────────────────────────────────────────
with st.spinner("Loading models and connections..."):
    try:
        groq_client, vectorstore, reranker, doc_store, bm25_index, bm25_corpus = _cached_load_models()
    except Exception as exc:
        st.error(str(exc))
        st.stop()

# ── Tracer (opt-in Langfuse, no-op if unconfigured) ──────────────────────────
tracer = get_tracer()

# ── Embedding function (used by semantic cache) ───────────────────────────────
def _embed_query(text: str) -> list[float]:
    """Embed a single string using the cached HF embedding model."""
    return vectorstore.embeddings.embed_query(text)

# ── Qdrant raw client (used by semantic cache) ────────────────────────────────
_qdrant_client = vectorstore.client


def _retrieve(subquery: str, hybrid: bool):
    return retrieve(subquery, vectorstore, reranker, doc_store, bm25_index, bm25_corpus, hybrid)


def _groq_failed(exc: APIError):
    """Show a message instead of a traceback once the SDK's retries are used up."""
    st.error(f"The language model is unavailable right now ({type(exc).__name__}). Please try again in a minute.")
    st.stop()


def _stream_answer(system_msg: str, user_msg: str):
    try:
        yield from stream_groq_answer(groq_client, GROQ_MODEL, system_msg, user_msg)
    except APIError as exc:
        _groq_failed(exc)


# ── Response Renderer Helper (Reruns without re-executing LLM) ────────────────
def render_active_response(data: dict):
    if not data:
        return
    st.write("---")
    if data.get("is_cache"):
        c = data["cache_result"]
        render_cache_badge(c.hit_type, c.similarity)
        st.markdown(c.answer)
        if c.sources_text:
            with st.expander("Sources (cached)"):
                st.markdown(c.sources_text)
        render_rating(0, data["query"], c.answer, _qdrant_client, data.get("trace_id"))
        st.caption(f"Returned from cache in {data['elapsed']:.2f}s")
    else:
        for item in data.get("subquery_data", []):
            st.subheader(f"Subquestion {item['idx']}: {item['subquery']}")
            if not item["sources"]:
                render_not_covered()
            elif item.get("ab_testing"):
                col_hybrid, col_dense = st.columns(2)
                with col_hybrid:
                    st.markdown("#### 🔵 Hybrid (BM25 + Dense + RRF)")
                    st.markdown(item["hybrid_text"])
                    render_sources(item["sources"])
                with col_dense:
                    st.markdown("#### 🟢 Pure Dense")
                    st.markdown(item["dense_text"])
                    render_sources(item["dense_sources"])
                st.caption(f"Prompt version used: {item['used_prompt_version']}")
                render_rating(item["idx"], item["subquery"], item["answer_text"], _qdrant_client, item.get("trace_id"))
            else:
                st.markdown(item["answer_text"])
                if item.get("guardrail"):
                    g = item["guardrail"]
                    render_guardrail_badge(g.label, g.explanation)
                st.caption(f"Prompt version used: {item['used_prompt_version']}")
                render_rating(item["idx"], item["subquery"], item["answer_text"], _qdrant_client, item.get("trace_id"))
                render_sources(item["sources"])
                ragas_key = item.get("ragas_key")
                if ragas_key:
                    render_ragas_scores(st.session_state["ragas_results"].get(ragas_key))

        st.caption(f"Completed in {data['elapsed']:.2f}s")

    render_run_history(st.session_state["prompt_runs"])


# ── UI Controls ───────────────────────────────────────────────────────────────
query = st.text_input(
    "Ask a medical question",
    placeholder="e.g. What is the inguinal canal and what are its contents?",
)
use_decomposition = st.checkbox("Use query decomposition", value=True)
ab_testing = st.checkbox("🔬 A/B Test: Compare Hybrid vs Pure Dense", value=False)

prompt_options = list(PROMPT_TEMPLATES.keys())
default_version = resolve_prompt_version(DEFAULT_PROMPT_VERSION)
default_index = prompt_options.index(default_version) if default_version in prompt_options else 0
active_prompt_version = st.selectbox(
    "Prompt version",
    options=prompt_options,
    index=default_index,
    format_func=lambda version: f"{version} - {PROMPT_TEMPLATES[version]['name']}",
)
st.caption(f"Active prompt version: {active_prompt_version}")

# Settings that change the answer — cached answers only match the same variant
cache_variant = f"{COLLECTION_NAME}|{active_prompt_version}|decomp={use_decomposition}|hybrid={USE_HYBRID_SEARCH}"


# ── Main Query Handler ────────────────────────────────────────────────────────
if st.button("Ask", type="primary") and query.strip():
    start_time = time.time()

    with tracer.trace("query-pipeline", query=query) as trace:
        trace_id = getattr(trace, "trace_id", None) if trace else None

        # ── Level 1 & 2: Cache check ──────────────────────────────────────
        # An A/B run needs two fresh answers, so it never reads the cache
        cache_result: CacheResult | None = (
            None if ab_testing else check_cache(query, cache_variant, _embed_query, _qdrant_client)
        )

        if cache_result is not None:
            st.session_state["prompt_runs"].append(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
                    "query": query,
                    "subquery": None,
                    "prompt_version": cache_result.prompt_version,
                    "model": "cache",
                    "sources_used": 0,
                    "cache_hit": True,
                }
            )
            st.session_state["active_response"] = {
                "is_cache": True,
                "query": query,
                "cache_result": cache_result,
                "elapsed": time.time() - start_time,
                "trace_id": trace_id,
            }
            render_active_response(st.session_state["active_response"])
        else:
            st.write("---")
            # ── Query decomposition ───────────────────────────────────────────
            t_decomp = Timer()
            if use_decomposition:
                try:
                    subqueries = extract_subquestions(groq_client, GROQ_MODEL, query)
                except APIError as exc:
                    _groq_failed(exc)
            else:
                subqueries = [query]
                
            tracer.log_generation(
                trace,
                name="decomposition",
                prompt=query,
                completion=str(subqueries),
                model=GROQ_MODEL,
                latency_ms=t_decomp.elapsed_ms(),
            )

            if not subqueries:
                st.warning("No subquestions generated. Try rephrasing your query.")
            else:
                full_answer_parts: list[str] = []
                full_sources_text_parts: list[str] = []
                subquery_data = []
                all_grounded = True

                for idx, subquery in enumerate(subqueries, start=1):
                    st.subheader(f"Subquestion {idx}: {subquery}")

                    _, sources = _retrieve(subquery, hybrid=ab_testing or USE_HYBRID_SEARCH)
                    if not sources:
                        render_not_covered()
                        subquery_data.append({"idx": idx, "subquery": subquery, "sources": []})
                        continue

                    # ── A/B Testing Mode ──────────────────────────────────────────
                    if ab_testing:
                        col_hybrid, col_dense = st.columns(2)

                        with col_hybrid:
                            st.markdown("#### 🔵 Hybrid (BM25 + Dense + RRF)")
                            h_sys, h_usr, h_ver = build_prompt(subquery, sources, active_prompt_version)
                            h_text = st.write_stream(_stream_answer(h_sys, h_usr))
                            render_sources(sources)

                        with col_dense:
                            st.markdown("#### 🟢 Pure Dense")
                            _, dense_sources = _retrieve(subquery, hybrid=False)
                            d_sys, d_usr, d_ver = build_prompt(subquery, dense_sources, active_prompt_version)
                            d_text = st.write_stream(_stream_answer(d_sys, d_usr))
                            render_sources(dense_sources)

                        st.caption(f"Prompt version used: {h_ver}")
                        st.session_state["prompt_runs"].append({
                            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
                            "query": query, "subquery": subquery,
                            "prompt_version": h_ver, "model": GROQ_MODEL,
                            "sources_used": len(sources), "cache_hit": False,
                            "mode": "ab_test",
                        })
                        render_rating(idx, subquery, h_text, _qdrant_client, trace_id)

                        subquery_data.append({
                            "idx": idx,
                            "subquery": subquery,
                            "ab_testing": True,
                            "hybrid_text": h_text,
                            "dense_text": d_text,
                            "dense_sources": dense_sources,
                            "sources": sources,
                            "answer_text": h_text,
                            "used_prompt_version": h_ver,
                            "guardrail": None,
                            "ragas_key": None,
                            "trace_id": trace_id,
                        })
                        continue

                    # ── Normal single-path retrieval ──────────────────────────────
                    system_msg, user_msg, used_prompt_version = build_prompt(subquery, sources, active_prompt_version)

                    t_gen = Timer()
                    # Placeholder so a guardrail retry can replace the first answer
                    answer_slot = st.empty()
                    with answer_slot.container():
                        answer_text = st.write_stream(_stream_answer(system_msg, user_msg))

                    tracer.log_generation(
                        trace,
                        name=f"generation-{idx}",
                        prompt=user_msg,
                        completion=answer_text,
                        model=GROQ_MODEL,
                        latency_ms=t_gen.elapsed_ms(),
                        metadata={"prompt_version": used_prompt_version, "subquery": subquery},
                    )

                    t_guard = Timer()
                    guardrail = check_hallucination(answer_text, format_context(sources), groq_client, GUARDRAIL_MODEL)
                    tracer.log_generation(
                        trace,
                        name=f"guardrail-{idx}",
                        prompt=user_msg[:500],
                        completion=guardrail.raw_output,
                        model=GUARDRAIL_MODEL,
                        latency_ms=t_guard.elapsed_ms(),
                        metadata={"label": guardrail.label},
                    )

                    if guardrail.label == "HALLUCINATED":
                        st.warning("⚠️ Guardrail triggered — regenerating with stricter prompt…")
                        stricter_system = (
                            system_msg
                            + " IMPORTANT: Only state facts that appear word-for-word in the numbered sources. "
                            "If the information is not explicitly in the sources, say so. "
                            "Do not infer or extrapolate under any circumstances."
                        )
                        t_regen = Timer()
                        answer_slot.empty()
                        with answer_slot.container():
                            answer_text = st.write_stream(_stream_answer(stricter_system, user_msg))

                        guardrail = check_hallucination(answer_text, format_context(sources), groq_client, GUARDRAIL_MODEL)
                        tracer.log_generation(
                            trace,
                            name=f"guardrail-retry-{idx}",
                            prompt=user_msg[:500],
                            completion=guardrail.raw_output,
                            model=GUARDRAIL_MODEL,
                            latency_ms=t_regen.elapsed_ms(),
                            metadata={"label": guardrail.label, "retry": True},
                        )

                    all_grounded = all_grounded and guardrail.is_grounded
                    render_guardrail_badge(guardrail.label, guardrail.explanation)
                    st.caption(f"Prompt version used: {used_prompt_version}")

                    st.session_state["prompt_runs"].append(
                        {
                            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
                            "query": query,
                            "subquery": subquery,
                            "prompt_version": used_prompt_version,
                            "model": GROQ_MODEL,
                            "sources_used": len(sources),
                            "cache_hit": False,
                            "guardrail": guardrail.label,
                        }
                    )

                    ragas_key = None
                    if random.random() < RAGAS_SAMPLE_RATE:
                        ragas_key = f"ragas_{idx}_{hash(subquery)}"
                        run_eval_async(
                            query=subquery,
                            answer=answer_text,
                            contexts=[s["text"] for s in sources],
                            results=st.session_state["ragas_results"],
                            key=ragas_key,
                            embeddings=vectorstore.embeddings,
                            tracer=tracer,
                            trace_id=trace_id,
                        )

                    render_rating(idx, subquery, answer_text, _qdrant_client, trace_id)
                    render_sources(sources)
                    if ragas_key:
                        render_ragas_scores(st.session_state["ragas_results"].get(ragas_key))

                    # Each sub-answer numbers its own sources from [1], so keep them labelled
                    full_answer_parts.append(f"### {subquery}\n\n{answer_text}")
                    full_sources_text_parts.append(f"### {subquery}\n\n{format_sources(sources)}")

                    subquery_data.append({
                        "idx": idx,
                        "subquery": subquery,
                        "ab_testing": False,
                        "sources": sources,
                        "answer_text": answer_text,
                        "used_prompt_version": used_prompt_version,
                        "guardrail": guardrail,
                        "ragas_key": ragas_key,
                        "trace_id": trace_id,
                    })

                combined_answer = "\n\n---\n\n".join(full_answer_parts)
                combined_sources = "\n\n".join(full_sources_text_parts)
                # Don't cache A/B comparisons, unanswered parts or answers that failed the guardrail
                if not ab_testing and all_grounded and len(full_answer_parts) == len(subqueries):
                    store_in_cache(
                        query=query,
                        variant=cache_variant,
                        answer=combined_answer,
                        sources_text=combined_sources,
                        prompt_version=active_prompt_version,
                        embedding_fn=_embed_query,
                        qdrant_client=_qdrant_client,
                    )

                elapsed = time.time() - start_time
                st.caption(f"Completed in {elapsed:.2f}s")
                render_run_history(st.session_state["prompt_runs"])

                st.session_state["active_response"] = {
                    "is_cache": False,
                    "query": query,
                    "subquery_data": subquery_data,
                    "elapsed": elapsed,
                }

elif st.session_state.get("active_response"):
    render_active_response(st.session_state["active_response"])