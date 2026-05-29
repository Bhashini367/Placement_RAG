import streamlit as st

from rag.loader import load_pdf
from rag.splitter import split_text_documents, process_table_chunks, combine_chunks
from rag.embeddings import get_embedding_model, create_vectorstore
from rag.retriever import create_hybrid_retriever
from rag.chain import create_chain
from rag.table_extractor import build_eligibility_chunks
from rag.graph_extractor import extract_graph_chunks

st.set_page_config(
    page_title="Placement Intelligence Assistant",
    page_icon="🎯"
)

st.title("🎯 Placement Intelligence Assistant")
st.caption("Ask anything about company eligibility, packages, interview rounds, and more.")


# ── RAG setup (runs once, cached) ────────────────────────────────────────────

@st.cache_resource
def setup_rag():

    pdf_path = "data/Placement_RAG_Dataset_Enhanced.pdf"

    # ── Step 1: Text extraction from PDF
    documents = load_pdf(pdf_path)
    text_chunks = split_text_documents(documents)

    # ── Step 2: Section 1 — Eligibility table
    # camelot extracts from PDF on first run, then loads from JSON cache
    eligibility_docs  = build_eligibility_chunks()        # 21 Documents
    table_chunks      = process_table_chunks(eligibility_docs)

    # ── Step 3: Graph/chart chunks
    graph_chunks = extract_graph_chunks(pdf_path)

    # ── Step 4: Combine all chunks
    all_chunks = combine_chunks(text_chunks, table_chunks)
    all_chunks.extend(graph_chunks)

    # ── Step 5: Vector store + hybrid retriever + chain
    vectorstore = create_vectorstore(all_chunks)
    retriever   = create_hybrid_retriever(vectorstore, all_chunks)
    chain       = create_chain(retriever)

    return chain, len(all_chunks)


# ── Load chain ────────────────────────────────────────────────────────────────

with st.spinner("Setting up RAG pipeline..."):
    chain, total_chunks = setup_rag()

st.success(f"Ready — {total_chunks} chunks indexed", icon="✅")


# ── Chat history ──────────────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []

# Render existing messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# ── Chat input ────────────────────────────────────────────────────────────────

user_question = st.chat_input("Ask about placements, eligibility, packages...")

if user_question:

    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.markdown(user_question)

    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):

            response = chain.invoke({"input": user_question})
            answer   = response["answer"]

            st.markdown(answer)

            # Show retrieved sources in expander
            if "context" in response and response["context"]:
                with st.expander("📄 Sources used", expanded=False):
                    for i, doc in enumerate(response["context"], 1):
                        section  = doc.metadata.get("section", "unknown")
                        company  = doc.metadata.get("company", "")
                        label    = f"{company} — {section}" if company else section
                        st.markdown(f"**Source {i}: {label}**")
                        st.caption(doc.page_content[:300] + "...")
                        st.divider()

    st.session_state.messages.append({"role": "assistant", "content": answer})