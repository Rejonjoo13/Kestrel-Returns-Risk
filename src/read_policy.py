
from pathlib import Path
from pypdf import PdfReader

pdf_files = list(Path("data/raw").glob("*ops-policy*.pdf"))

if not pdf_files:
    print("Policy PDF not found.")
else:
    reader = PdfReader(str(pdf_files[0]))

    print("POLICY FILE:", pdf_files[0].name)
    print("NUMBER OF PAGES:", len(reader.pages))

    for page_number, page in enumerate(reader.pages, start=1):
        print(f"\n{'=' * 25} PAGE {page_number} {'=' * 25}")
        print(page.extract_text() or "No readable text on this page.")
