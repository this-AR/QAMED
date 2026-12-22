"""
QAMed — Streamlit UI Components

Reusable rendering functions for the Streamlit interface.
Each function handles a self-contained UI block.
"""

import streamlit as st


from services.observability import get_tracer
from services.ratings import save_rating


def format_sources(sources: list[dict]) -> str:
    """Markdown list of sources, numbered like the [n] citations in the answer."""
    blocks = []
    for i, source in enumerate(sources, 1):
        pages = source.get("book_pages") or ["N/A"]
        page = f"p. {pages[0]}" if len(pages) == 1 else f"pp. {min(pages)}–{max(pages)}"
        blocks.append(f"**[{i}] {source.get('chapter')} › {source.get('section')}** ({page})\n\n{source['text']}")
    return "\n\n---\n\n".join(blocks)


def render_sources(sources: list[dict]):
    """Render the 'View sources' expander with the sections the answer cites."""
    with st.expander("View sources"):
        st.markdown(format_sources(sources))


@st.fragment
def render_rating(idx: int, subquery: str, answer: str, qdrant_client, trace_id: str | None = None):
    """Render the answer rating slider and submit button as an independent fragment."""
    rating_key = f"rating_{idx}_{hash(subquery)}"
    saved_rating = st.session_state.get("ratings", {}).get(subquery)
    default_val = saved_rating if saved_rating is not None else 7

    col1, col2 = st.columns([3, 1])
    with col1:
        rating = st.slider("Rate this answer", 1, 10, default_val, key=rating_key)
    with col2:
        if st.button("Submit", key=f"submit_{rating_key}"):
            try:
                save_rating(qdrant_client, subquery, answer, rating, trace_id)
            except Exception as exc:
                st.error(f"Could not save your rating ({type(exc).__name__}). Please try again.")
                return
            st.session_state["ratings"][subquery] = rating
            
            # Log score to Langfuse if tracing is enabled
            if trace_id:
                tracer = get_tracer()
                if tracer.enabled and hasattr(tracer._client, "create_score"):
                    try:
                        tracer._client.create_score(
                            trace_id=trace_id,
                            name="user-rating",
                            value=float(rating),
                            data_type="NUMERIC",
                            comment=f"Rating for subquery: {subquery}"
                        )
                    except Exception:
                        pass # Silently ignore network errors for metrics
            
            st.success(f"Saved {rating}/10")
        elif saved_rating is not None:
            st.caption(f"Saved rating: {saved_rating}/10")



def render_run_history(prompt_runs: list):
    """Render the 'Prompt run history' expander."""
    with st.expander("Prompt run history"):
        for item in reversed(prompt_runs[-20:]):
            badge = "⚡ cached" if item.get("cache_hit", False) else ""
            st.markdown(
                f"- **{item['timestamp']}** | version={item.get('prompt_version')} | "
                f"model={item['model']} | sources={item.get('sources_used', 0)} "
                f"{'| ' + badge if badge else ''}"
            )


def render_cache_badge(hit_type: str, similarity: float | None = None):
    """Show a green badge when an answer is returned from cache."""
    if hit_type == "exact":
        st.success("⚡ **Exact cache hit** — answer returned instantly from cache.")
    elif hit_type == "semantic":
        sim_str = f" (similarity: {similarity:.3f})" if similarity else ""
        st.success(f"⚡ **Semantic cache hit**{sim_str} — answer retrieved from similar past query.")


def render_guardrail_badge(label: str, explanation: str):
    """Show grounded / unverified / hallucination badge below an answer."""
    if label == "GROUNDED":
        st.caption("✅ Guardrail: answer is grounded in retrieved sources.")
    elif label == "UNVERIFIED":
        st.warning(f"⚠️ **Not verified**: this answer was not checked against its sources. _{explanation}_")
    else:
        st.warning(
            f"⚠️ **Guardrail warning**: potential hallucination detected.\n\n"
            f"_{explanation}_\n\n"
            "Answer shown with caution — verify against sources."
        )


def render_not_covered():
    """Shown instead of an answer when nothing in the book matches the question."""
    st.info("This doesn't seem to be covered in the textbook, so no answer was generated. "
            "Try rephrasing if you think it should be.")


def render_ragas_scores(scores):
    """
    Render RAGAS scores in a collapsed expander.
    `scores` is a RagasScores dataclass or None (pending).
    """
    with st.expander("📊 Evaluation scores (RAGAS)"):
        if scores is None:
            # A browser refresh starts a new session and loses scores; any rerun shows them
            st.info("Evaluation running in background… scores appear on your next interaction (e.g. submitting a rating).")
        elif scores.error:
            st.warning(f"RAGAS evaluation failed: {scores.error}")
        else:
            col1, col2 = st.columns(2)
            with col1:
                _score_metric("Faithfulness", scores.faithfulness)
            with col2:
                _score_metric("Answer Relevancy", scores.answer_relevancy)


def _score_metric(label: str, value: float | None):
    if value is None:
        st.metric(label, "N/A")
    else:
        color = "🟢" if value >= 0.7 else ("🟡" if value >= 0.4 else "🔴")
        st.metric(label, f"{color} {value:.2f}")
