import pytesseract

from pdf2image import convert_from_path

from langchain_core.documents import Document

# Windows tesseract path
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


def extract_graph_chunks(pdf_path):

    graph_chunks = []

    # Convert PDF pages to images
    pages = convert_from_path(pdf_path,
                              poppler_path = r"C:\Users\BHASHINI\Downloads\Release-26.02.0-0\poppler-26.02.0\Library\bin",
                              dpi=150)

    for page_number, page in enumerate(pages):

        # OCR extraction
        extracted_text = pytesseract.image_to_string(page)

        # Clean text
        extracted_text = extracted_text.strip()

        # Ignore very small OCR outputs
        if len(extracted_text) < 50:
            continue

        doc = Document(
            page_content=extracted_text,
            metadata={
                "type": "graph",
                "page": page_number + 1
            }
        )

        graph_chunks.append(doc)

    return graph_chunks