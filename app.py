import streamlit as st
from rag.embeddings import create_vectorstore
from rag.loader import load_pdf
from rag.splitter import split_text_documents
from rag.embeddings import get_embedding_model
from rag.retriever import create_hybrid_retriever
from rag.chain import create_chain
from rag.table_extractor import extract_tables

from rag.graph_extractor import extract_graph_chunks

from rag.splitter import (
    split_text_documents,
    process_table_chunks,
    combine_chunks
)

st.set_page_config(
    page_title="Hybrid RAG App",
    page_icon="📚"
)

st.title("📚 Hybrid RAG Application")

# Load and process PDF only once
@st.cache_resource
@st.cache_resource
def setup_rag():

    pdf_path = "data/Placement_RAG_Dataset_Enhanced.pdf"

    # TEXT EXTRACTION
    documents = load_pdf(pdf_path)

    # TEXT CHUNKING
    text_chunks = split_text_documents(documents)

    # TABLE EXTRACTION
    table_chunks_raw = extract_tables(pdf_path)

    table_chunks = process_table_chunks(table_chunks_raw)

    # GRAPH OCR EXTRACTION
    graph_chunks = extract_graph_chunks(pdf_path)

    # COMBINE ALL CHUNKS
    all_chunks = combine_chunks(
        text_chunks,
        table_chunks
    )

    # Add graph chunks
    all_chunks.extend(graph_chunks)

    # CREATE VECTOR DB
    vectorstore = create_vectorstore(all_chunks)

    # CREATE RETRIEVER
    retriever = create_hybrid_retriever(
        vectorstore,
        all_chunks
    )

    # CREATE RAG CHAIN
    chain = create_chain(retriever)

    return chain

chain = setup_rag()

# User question
user_question = st.chat_input(
    "Ask a question about the PDF..."
)

if user_question:

    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            response = chain.invoke({
                "input": user_question
            })

            answer = response["answer"]

            st.markdown(answer)