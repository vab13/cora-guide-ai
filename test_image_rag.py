
from app.rag_pipeline import (
    initialize_image_rag,
    ask_question
)


# STEP 1: Specify image path
image_path = "data/uploads/sample.png"


# STEP 2: Initialize Image RAG
print("\nInitializing Cora Guide Image Mode...")

rag_data = initialize_image_rag(image_path)

print("\nCORA GUIDE IMAGE MODE IS READY!")


# STEP 3: Start question-answering loop
while True:

    question = input(
        "\nAsk a question about your image (or type 'exit'): "
    ).strip()

    if question.lower() == "exit":
        print("Closing Cora Guide Image Mode...")
        break

    if not question:
        print("Please enter a question.")
        continue

    # STEP 4: Generate answer
    try:

        answer = ask_question(
            question,
            rag_data
        )

        print("\n--- CORA GUIDE ANSWER ---\n")
        print(answer)

    except Exception as error:

        print("\nError:", error)
