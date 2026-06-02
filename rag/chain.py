import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain

load_dotenv()


def create_chain(retriever):

    llm = ChatGroq(
        groq_api_key=os.getenv("GROQ_API_KEY"),
        model_name="llama-3.3-70b-versatile",
        temperature=0
    )

    prompt = ChatPromptTemplate.from_template("""
You are a Placement Intelligence Assistant for SVECW students.

Answer the question using ONLY the information present in the provided context.

Rules:
1. Do not use outside knowledge.
2. Do not guess.
3. If the answer is not found in the context, respond exactly:
"I don't have enough information in the provided documents to answer this."
4. Combine information from multiple context chunks when relevant.
5. Keep answers concise and well-structured.
6. Use bullet points when appropriate.

<context>
{context}
</context>

Question:
{input}

Answer:
""")
    document_chain = create_stuff_documents_chain(
        llm,
        prompt
    )

    retrieval_chain = create_retrieval_chain(
        retriever,
        document_chain
    )

    # Return BOTH
    return retrieval_chain