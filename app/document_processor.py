import os 
import pymupdf
from docx import Document

def extract_pdf(file_path):


    extracted_data = []

    pdf_document = pymupdf.open(file_path)

    try:
        for page_number, page in enumerate(pdf_document, start=1):

            text = page.get_text("text").strip()

            if text:
                extracted_data.append({
                    "page_number": page_number,
                    "text": text
                })

    finally:
        pdf_document.close()

    return extracted_data

def extract_docx(file_path):


    document = Document(file_path)

    paragraphs = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()

        if text:
            paragraphs.append(text)

    combined_text = "\n".join(paragraphs)

    if not combined_text:
        raise ValueError("The DOCX document contains no readable paragraphs.")

    return [{
        "page_number": None,
        "text": combined_text
    }]


def process_document(file_path):
    """
    Identify the document type and extract its text.
    """

    # First, check the file extension
    file_extension = os.path.splitext(file_path)[1].lower()

    # Reject unsupported file formats
    if file_extension not in [".pdf", ".docx"]:
        raise ValueError("Only PDF and DOCX files are supported.")

    # Now check whether the file exists
    if not os.path.isfile(file_path):
        raise FileNotFoundError("Document not found.")

    # Process the supported document
    if file_extension == ".pdf":
        return extract_pdf(file_path)

    elif file_extension == ".docx":
        return extract_docx(file_path)
