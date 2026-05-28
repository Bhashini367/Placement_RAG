from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever

def create_hybrid_retriever(chunks, embeddings):

    # FAISS Retriever
    vectorstore = FAISS.from_documents(
        chunks,
        embeddings
    )

    faiss_retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3}
    )

    # BM25 Retriever
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = 3

    # Hybrid Retriever
    hybrid_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, faiss_retriever],
        weights=[0.5, 0.5]
    )

    return hybrid_retriever