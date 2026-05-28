from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


def split_text_documents(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    text_chunks = text_splitter.split_documents(documents)

    return text_chunks


def process_table_chunks(table_chunks):

    processed_table_chunks = []

    for chunk in table_chunks:

        doc = Document(
            page_content=chunk["content"],
            metadata=chunk["metadata"]
        )

        processed_table_chunks.append(doc)

    return processed_table_chunks


def combine_chunks(text_chunks, table_chunks):

    all_chunks = []

    all_chunks.extend(text_chunks)

    all_chunks.extend(table_chunks)

    return all_chunks