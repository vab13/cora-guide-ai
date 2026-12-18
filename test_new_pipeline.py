
from app.rag_pipeline import initialize_rag, ask_question


# STEP 1: Initialize the RAG pipeline
file_path = "data/uploads/mytest.pdf"

print("\nInitializing Cora Guide...")

rag_data = initialize_rag(file_path)

print("\nCORA GUIDE IS READY!")


# STEP 2: Start the question-answering loop
while True:

    question = input(
        "\nAsk a question (or type 'exit'): "
    ).strip()

    if question.lower() == "exit":
        print("Closing Cora Guide...")
        break

    if not question:
        print("Please enter a question.")
        continue

    # STEP 3: Generate answer
    try:
        answer = ask_question(question, rag_data)

        print("\n--- CORA GUIDE ANSWER ---\n")
        print(answer)

    except Exception as error:
        print("\nError:", error)
