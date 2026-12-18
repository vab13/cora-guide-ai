
import os
import cv2
import easyocr


# STEP 1: Load the OCR model
def load_ocr_reader():

    reader = easyocr.Reader(
        ["en"],
        gpu=False
    )

    return reader


# STEP 2: Extract text from an image
def extract_image_text(image_path, reader):

    # Check whether the image exists
    if not os.path.isfile(image_path):
        raise FileNotFoundError("Image not found.")

    # Read image using OpenCV
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Unable to read the image.")

    # Convert BGR image to RGB
    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    # Extract text using EasyOCR
    results = reader.readtext(
        image,
        detail=1,
        paragraph=False
    )

    extracted_lines = []

    for result in results:

        detected_text = result[1].strip()

        if detected_text:
            extracted_lines.append(detected_text)

    # Combine extracted text
    combined_text = "\n".join(extracted_lines)

    if not combined_text:
        raise ValueError("No readable text found in the image.")

    # Return data in the format used by our document pipeline
    return [
        {
            "page_number": 1,
            "text": combined_text
        }
    ]
