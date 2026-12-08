
from app.llm_generator import generate_answer

question = "What is Artificial Intelligence?"

context = """
Page 1:
Artificial Intelligence enables computers
to perform tasks that normally require
human intelligence.
"""

answer = generate_answer(question, context)

print("\n--- CORA GUIDE ANSWER ---")
print(answer)
