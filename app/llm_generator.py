import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env", override=True)

api_key = os.getenv("GEMINI_API_KEY")

print("API key loaded:", bool(api_key))

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file.")

client = genai.Client(api_key=api_key)

def generate_answer(question, context):

    prompt = f"""
    You are Cora Guide, an AI document assistant.

    Answer the user's question using only the
    information provided in the document context.

    If the answer is not available in the context,
    clearly say that the document does not provide
    enough information.

    Include page references wherever available.

    Document Context:
    {context}

    User Question:
    {question}

    Answer:
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=prompt
    )

    return response.text