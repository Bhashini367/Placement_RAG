from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_community.vectorstores import FAISS


def get_embedding_model():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return embeddings


def create_vectorstore(chunks):

    embeddings = get_embedding_model()

    vectorstore = FAISS.from_documents(
        chunks,
        embeddings
    )

    return vectorstore