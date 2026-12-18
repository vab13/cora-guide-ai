
from app.image_processor import (
    load_ocr_reader,
    extract_image_text
)


# STEP 1: Specify image path
image_path = "data/uploads/sample.png"


# STEP 2: Load OCR model
print("\nLoading EasyOCR model...")

reader = load_ocr_reader()

print("OCR model loaded successfully!")


# STEP 3: Extract text
print("\nExtracting text from image...")

try:

    documents = extract_image_text(
        image_path,
        reader
    )

    # STEP 4: Display extracted text
    print("\n--- EXTRACTED IMAGE TEXT ---\n")

    for document in documents:

        print("Page:", document["page_number"])
        print(document["text"])

    print("\nText extraction completed successfully!")

except Exception as error:

    print("\nOCR Error:", error)
