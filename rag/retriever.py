from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever


def create_hybrid_retriever(vectorstore, documents):

    # FAISS retriever
    faiss_retriever = vectorstore.as_retriever(
        search_kwargs={"k": 5}
    )

    # BM25 retriever
    bm25_retriever = BM25Retriever.from_documents(documents)

    bm25_retriever.k = 5

    # Hybrid retriever
    hybrid_retriever = EnsembleRetriever(
        retrievers=[faiss_retriever, bm25_retriever],
        weights=[0.5, 0.5]
    )

    return hybrid_retriever