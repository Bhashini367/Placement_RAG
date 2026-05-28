import pdfplumber


def extract_tables(pdf_path):

    table_chunks = []

    with pdfplumber.open(pdf_path) as pdf:

        for page_number, page in enumerate(pdf.pages):

            tables = page.extract_tables()

            for table in tables:

                # Skip empty tables
                if not table:
                    continue

                headers = table[0]

                rows = table[1:]

                for row in rows:

                    # Skip invalid rows
                    if not row:
                        continue

                    # Convert row into dictionary
                    row_data = {}

                    for header, value in zip(headers, row):

                        if header:
                            row_data[header] = value

                    # Convert structured row into text
                    row_text = ", ".join(
                        f"{key}: {value}"
                        for key, value in row_data.items()
                    )

                    table_chunks.append({
                        "content": row_text,
                        "metadata": {
                            "type": "table",
                            "page": page_number + 1
                        }
                    })

    return table_chunks