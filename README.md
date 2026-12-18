# Cora Guide
### AI-Powered Document Intelligence & Research Assistant

Cora Guide is an independent AI-powered document intelligence platform that enables users to upload documents, interact with their content, and receive context-aware answers supported by relevant document citations.

Built using Retrieval-Augmented Generation (RAG), the application combines semantic retrieval, hybrid search, and large language models to make document analysis and information retrieval more efficient.

## Key Features

- **Multi-Document Upload:** Upload and process multiple documents.
- **Semantic Search:** Retrieve relevant information based on contextual meaning.
- **Hybrid Search:** Combine different retrieval techniques to improve search relevance.
- **RAG-Based Question Answering:** Generate context-aware responses using retrieved document content.
- **Source Citations:** Provide document references to support generated answers.
- **Conversation Memory:** Maintain conversational context across interactions.
- **Document Summarization:** Generate concise summaries of uploaded documents.
- **RAG Evaluation:** Evaluate retrieval and answer-generation performance.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| Backend | FastAPI |
| Large Language Model | Google Gemini API |
| Embeddings | Sentence Transformers |
| Vector Database | FAISS |
| AI Architecture | Retrieval-Augmented Generation (RAG) |

## How It Works

1. **Document Upload:** Users upload documents to the application.
2. **Text Extraction:** Document content is extracted and prepared for processing.
3. **Text Chunking:** Extracted content is divided into smaller, manageable chunks.
4. **Embedding Generation:** Sentence Transformers converts text chunks into vector embeddings.
5. **Vector Storage:** FAISS stores and indexes embeddings for efficient retrieval.
6. **Information Retrieval:** Relevant document chunks are retrieved using search techniques.
7. **Answer Generation:** Gemini generates context-aware answers using retrieved information.
8. **Source Attribution:** Relevant document citations are provided alongside generated answers.

## Project Highlights

- Implements an end-to-end RAG pipeline.
- Combines document processing, embedding generation, and vector search.
- Supports context-aware document question answering.
- Integrates image-processing capabilities.
- Includes testing and evaluation components.

## Repository Structure

```text
Cora-Guide/
│
├── app/
│   ├── ai_actions.py
│   ├── document_processor.py
│   ├── embedding_generator.py
│   ├── image_processor.py
│   ├── llm_generator.py
│   ├── rag_pipeline.py
│   ├── text_chunker.py
│   └── vector_store.py
│
├── evaluation/
├── data/
├── streamlit_app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/vab13/Cora-Guide.git
cd Cora-Guide
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API Key

Create a `.env` file in the project root and add your Gemini API key:

```env
GEMINI_API_KEY=your_api_key_here
```

Never commit your actual API key to GitHub.

### 5. Run the Application

```bash
streamlit run streamlit_app.py
```

## Author

**Vaibhav Mishra**

B.Tech – Computer Science & Engineering (Data Science)

GitHub: [@vab13](https://github.com/vab13)

---

*An independent project exploring Retrieval-Augmented Generation, document intelligence, and AI-powered information retrieval.*