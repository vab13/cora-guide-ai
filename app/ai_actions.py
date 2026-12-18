
from app.llm_generator import generate_answer


# ==================================================
# GET DOCUMENT CONTEXT
# ==================================================

def get_document_context(rag_data, max_chars=20000):

    chunks = rag_data.get("chunks", [])

    context_parts = []

    for chunk in chunks:

        page_number = chunk.get("page_number", "Unknown")
        text = chunk.get("text", "")

        context_parts.append(
            f"[Page {page_number}]\n{text}"
        )

    context = "\n\n".join(context_parts)

    return context[:max_chars]


# ==================================================
# GENERATE DOCUMENT ACTION
# ==================================================

def generate_document_action(action, rag_data, extra=""):

    context = get_document_context(rag_data)

    if not context.strip():

        return "No document content is available."

    prompts = {

        # ------------------------------------------
        # 1. SUMMARIZE
        # ------------------------------------------

        "Summarize": """
        You are Cora Guide, an AI document assistant.

        Create a clear and structured summary of the
        provided document.

        Include:

        1. Overview
        2. Main topics
        3. Important findings
        4. Key takeaways

        Keep the summary concise and easy to understand.

        Use only the supplied document context.
        Do not invent information.
        """,

        # ------------------------------------------
        # 2. GENERATE QUESTIONS
        # ------------------------------------------

        "Generate Questions": f"""
        You are an academic question generator.

        Generate study questions based on the document.

        Question type: {extra}

        Include:
        - Questions
        - Correct answers
        - Short explanations

        Ensure that every answer is supported by
        the supplied document context.

        Do not invent facts.
        """,

        # ------------------------------------------
        # 3. CREATE NOTES
        # ------------------------------------------

        "Create Notes": """
        Convert the document into structured study notes.

        Organize the notes using:

        1. Main headings
        2. Subheadings
        3. Important definitions
        4. Explanations
        5. Important bullet points

        Keep the original terminology wherever possible.

        Do not remove important information.
        """,

        # ------------------------------------------
        # 4. KEY POINTS
        # ------------------------------------------

        "Key Points": """
        Extract the most important points from the document.

        Present them as numbered bullet points.

        Focus on:
        - Important concepts
        - Main findings
        - Important definitions
        - Key takeaways

        Include page references wherever possible.
        """,

        # ------------------------------------------
        # 5. EXPLAIN CONCEPT
        # ------------------------------------------

        "Explain Concept": f"""
        You are Cora Guide, a learning assistant.

        Explain the following concept using the document.

        Concept: {extra}

        Use:
        - Simple language
        - Step-by-step explanations
        - Examples only when supported by the document

        Do not invent information.
        If the concept is not discussed in the document,
        clearly mention that.
        """,

        # ------------------------------------------
        # 6. FLASHCARDS
        # ------------------------------------------

        "Flashcards": """
        Generate useful study flashcards from the document.

        Follow this format:

        Flashcard 1

        Question:
        Answer:

        Flashcard 2

        Question:
        Answer:

        Create concise questions and answers.

        Focus on important concepts, definitions and facts.
        Use only the supplied document context.
        """
    }

    # Check selected action
    if action not in prompts:

        return "Unsupported action selected."

    # Generate response using Gemini
    answer = generate_answer(
        prompts[action],
        context
    )

    return answer
