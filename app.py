"""Streamlit UI: streamlit run app.py"""
import streamlit as st

from pdfpilot.pipeline import MODES, PDFPilot

st.set_page_config(page_title="PDFPilot", page_icon="📄", layout="wide")
LABELS = {
    "bm25": "BM25 only",
    "dense": "Dense only",
    "hybrid": "Hybrid (RRF)",
    "hybrid_rerank": "Hybrid + Reranker",
}


@st.cache_resource
def get_pilot() -> PDFPilot:
    return PDFPilot()


pilot = get_pilot()
st.title("📄 PDFPilot")
st.caption("Hybrid search (BM25 + embeddings) with cross-encoder re-ranking and page citations")

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Library")
    uploads = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if uploads and st.button("Index uploaded files", type="primary"):
        for f in uploads:
            dest = pilot.pdf_dir / f.name
            dest.write_bytes(f.getbuffer())
            with st.spinner(f"Parsing and indexing {f.name}…"):
                n = pilot.ingest(dest)
            st.success(f"{f.name}: {n} chunks")

    docs = pilot.index.docs()
    selected = st.multiselect("Search in", docs, default=docs)
    for d in docs:
        if st.button(f"🗑 Remove {d}", key=f"rm_{d}"):
            pilot.delete(d)
            st.rerun()

    st.header("Retrieval")
    mode = st.selectbox("Mode", MODES, index=3, format_func=LABELS.get)
    top_k = st.slider("Sources to use", 3, 10, 6)
    retrieval_only = st.checkbox("Retrieval only (skip LLM)", value=False)
    show_pages = st.checkbox("Show highlighted page previews", value=True)

# ---------------- Main ----------------
with st.form("ask"):
    query = st.text_input("Ask something about your PDFs", placeholder="e.g. What does section 4.2 say about refunds?")
    submitted = st.form_submit_button("Search")

if submitted and query:
    if not docs:
        st.warning("Upload and index at least one PDF first.")
        st.stop()
    with st.spinner("Searching…"):
        if retrieval_only:
            hits, timings = pilot.retrieve(query, mode, top_k, selected)
            answer = None
        else:
            out = pilot.answer(query, mode, top_k, selected)
            hits, timings, answer = out["hits"], out["timings"], out["answer"]

    if answer:
        st.subheader("Answer")
        st.markdown(answer)
    st.caption("Latency (ms): " + " · ".join(f"{k.replace('_ms', '')}: {v}" for k, v in timings.items()))

    st.subheader("Sources")
    for i, h in enumerate(hits, start=1):
        c = h.chunk
        pages = ", ".join(map(str, c.pages))
        title = f"[{i}] {c.doc} · p.{pages} · {c.section or '—'} · {c.kind}"
        with st.expander(title, expanded=(i <= 2)):
            ranks = f"BM25 rank: {h.bm25_rank or '–'} · Dense rank: {h.dense_rank or '–'} · Score: {h.score:.4f}"
            st.caption(ranks)
            left, right = st.columns([3, 2])
            left.markdown(c.text)
            if show_pages:
                right.image(pilot.render_page(c.doc, c.pages[0], c.spans),  width="stretch")
