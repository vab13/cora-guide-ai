from app.document_processor import process_document
from app.text_chunker import chunk_documents


documents = process_document("data/uploads/sample.pdf")


chunks = chunk_documents(
    documents,
    chunk_size=80,
    chunk_overlap=20
)


print("\nTOTAL CHUNKS:",len(chunks))

for chunk in chunks:

    print("Chunk ID:", chunk["chunk_id"])
    print("Page Number:", chunk["page_number"])
    print("Text:", chunk["text"])