
from app.document_processor import process_document

pdf_path = "data/uploads/sample.pdf"
docx_path = "data/uploads/sample.docx"

# Test PDF
print("\n========== PDF EXTRACTION ==========")

pdf_data = process_document(pdf_path)

for item in pdf_data:
    print("Page:", item["page_number"])
    print("Text:", item["text"])


# Test DOCX
print("\n========== DOCX EXTRACTION ==========")

docx_data = process_document(docx_path)

for item in docx_data:
    print("Page:", item["page_number"])
    print("Text:", item["text"])
