import pdfplumber
import pandas as pd

from langchain_core.documents import Document


def extract_tables(pdf_path):

    all_table_chunks = []

    all_dataframes = []

    with pdfplumber.open(pdf_path) as pdf:

        for page_number, page in enumerate(pdf.pages):

            tables = page.extract_tables()

            for table in tables:

                if not table or len(table) < 2:
                    continue

                headers = table[0]

                rows = table[1:]

                try:
                    # Create dataframe
                    df = pd.DataFrame(rows, columns=headers)

                    # Store dataframe
                    all_dataframes.append(df)

                    # Create semantic row chunks
                    for _, row in df.iterrows():

                        row_text = ", ".join(
                            f"{col}: {row[col]}"
                            for col in df.columns
                        )

                        doc = Document(
                            page_content=row_text,
                            metadata={
                                "type": "table",
                                "page": page_number + 1
                            }
                        )

                        all_table_chunks.append(doc)

                except Exception as e:
                    print(f"Table processing error: {e}")

    return all_table_chunks, all_dataframes