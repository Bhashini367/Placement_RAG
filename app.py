import streamlit as st

from rag.loader import load_pdf
from rag.splitter import (
    split_text_documents,
    combine_chunks,
)
from rag.embeddings import create_vectorstore
from rag.retriever import create_hybrid_retriever
from rag.chain import create_chain
from rag.graph_extractor import extract_graph_chunks
from rag.eligibility_qa import (
    answer_eligibility_question,
)


st.set_page_config(
    page_title="Placement Intelligence Assistant",
    page_icon="🎯",
)

st.title("🎯 Placement Intelligence Assistant")

st.caption(
    "Ask anything about company eligibility, "
    "packages, interview rounds, and more."
)


# ==================================================
# RAG Setup
# ==================================================

@st.cache_resource
def setup_rag():

    pdf_path = (
        "data/Placement_RAG_Dataset_Enhanced.pdf"
    )

    # Text chunks
    documents = load_pdf(pdf_path)

    text_chunks = split_text_documents(
        documents
    )

    # Graph chunks
    graph_chunks = extract_graph_chunks(
        pdf_path
    )

    # Combine all retrieval chunks
    all_chunks = combine_chunks(
        text_chunks,
        graph_chunks,
    )

    # Vector Store
    vectorstore = create_vectorstore(
        all_chunks
    )

    # Retriever
    retriever = create_hybrid_retriever(
        vectorstore,
        all_chunks,
    )

    # RAG Chain
    chain = create_chain(
        retriever
    )

    return chain, len(all_chunks)


# ==================================================
# Load Once
# ==================================================

try:

    with st.spinner(
        "Setting up RAG pipeline..."
    ):

        chain, total_chunks = setup_rag()

except Exception as e:

    st.error(
        f"Failed to initialize system: {e}"
    )

    st.stop()

st.success(
    f"Ready — {total_chunks} chunks indexed",
    icon="✅",
)


# ==================================================
# Chat History
# ==================================================

if "messages" not in st.session_state:

    st.session_state.messages = []


for msg in st.session_state.messages:

    with st.chat_message(
        msg["role"]
    ):

        st.markdown(
            msg["content"]
        )


# ==================================================
# Chat Input
# ==================================================

user_question = st.chat_input(
    "Ask about placements, eligibility, packages..."
)


if user_question:

    # Store user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_question,
        }
    )

    with st.chat_message("user"):

        st.markdown(
            user_question
        )

    with st.chat_message("assistant"):

        with st.spinner(
            "Thinking..."
        ):

            # ----------------------------------
            # Try Pandas-based QA first
            # ----------------------------------

            answer = (
                answer_eligibility_question(
                    user_question
                )
            )

            response = None

            # ----------------------------------
            # Fallback to RAG
            # ----------------------------------

            if answer is None:

                response = chain.invoke(
                    {
                        "input": user_question
                    }
                )

                answer = response[
                    "answer"
                ]

            st.markdown(
                answer
            )

            # ----------------------------------
            # Sources (only for RAG)
            # ----------------------------------

            if (
                response is not None
                and "context" in response
                and response["context"]
            ):

                with st.expander(
                    f"📄 Sources used "
                    f"({len(response['context'])})",
                    expanded=False,
                ):

                    for i, doc in enumerate(
                        response["context"],
                        start=1,
                    ):

                        section = (
                            doc.metadata.get(
                                "section",
                                "unknown",
                            )
                        )

                        company = (
                            doc.metadata.get(
                                "company",
                                "",
                            )
                        )

                        label = (
                            f"{company} — {section}"
                            if company
                            else section
                        )

                        st.markdown(
                            f"**Source {i}: "
                            f"{label}**"
                        )

                        st.caption(
                            doc.page_content[:300]
                            + "..."
                        )

                        st.divider()

    # Store assistant message
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
        }
    )