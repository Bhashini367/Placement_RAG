import streamlit as st

from rag.loader import load_pdf
from rag.splitter import split_documents
from rag.embeddings import get_embedding_model
from rag.retriever import create_hybrid_retriever
from rag.chain import create_chain

st.set_page_config(
    page_title="Hybrid RAG App",
    page_icon="📚"
)

st.title("📚 Hybrid RAG Application")

# Load and process PDF only once
@st.cache_resource
def setup_rag():

    documents = load_pdf("data/Placement_RAG_Dataset_Enhanced.pdf")

    chunks = split_documents(documents)

    embeddings = get_embedding_model()

    retriever = create_hybrid_retriever(
        chunks,
        embeddings
    )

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