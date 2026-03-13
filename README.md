# Research Paper QA Assistant

A multi-PDF RAG (Retrieval-Augmented Generation) application built with Streamlit, designed to help you ask natural language questions about uploaded research papers.

## Overview
This application allows researchers, students, and professionals to upload multiple PDF research papers, automatically index their contents, and ask questions. The system retrieves the most relevant excerpts and generates grounded answers based strictly on the uploaded text. If an OpenAI API key is provided, it uses a powerful LLM to synthesize the answer. Otherwise, it gracefully falls back to displaying the most relevant retrieved chunks.

## Features
- **Multi-PDF Upload**: Upload one or more PDFs from the sidebar.
- **PDF Parsing**: Automatically extracts text and page numbers from documents.
- **Text Chunking**: Intelligently chunks text with overlap to maintain context.
- **Sentence-Transformer Embeddings**: Uses `all-MiniLM-L6-v2` for fast and accurate semantic embeddings.
- **FAISS Vector Search**: Efficient L2 distance similarity search to find relevant context.
- **Grounded Answers**: LLM responses are strictly grounded in the retrieved context.
- **Source Citations**: Answers include references to the source file name, page number, and snippets.
- **Chat History**: Maintains the conversation during your session.
- **Fallback Mode**: Works locally without an API key by directly routing top retrieved chunks to the user.

## Architecture
The pipeline follows a standard RAG workflow:
1. **PDF Upload** -> 2. **Text Extraction** -> 3. **Chunking** -> 4. **Embeddings (Sentence Transformers)** -> 5. **FAISS Retrieval** -> 6. **Answer Generation (LLM / Fallback)**

## Project Structure
```
research-paper-qa-assistant/
├── app.py                  # Main Streamlit application
├── requirements.txt        # Project dependencies
├── README.md               # Project documentation
├── data/
│   └── sample_papers/      # Placeholder for test PDFs
├── src/
│   ├── pdf_loader.py       # PDF text extraction
│   ├── chunker.py          # Semantic text chunking
│   ├── embedder.py         # Embedding generation
│   ├── vector_store.py     # FAISS vector index management
│   ├── llm_client.py       # LLM generation and fallback logic
│   ├── rag_pipeline.py     # End-to-end orchestration
│   └── utils.py            # Helpers and Env Var management
└── artifacts/
    └── faiss_index/        # Persistence directory for FAISS and Metadata
```

## Installation
Ensure you have Python 3.8+ installed.

1. Clone the repository:
```bash
git clone https://github.com/Girijaesh/research-paper-qa-assistant.git
cd research-paper-qa-assistant
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. (Optional) Set your OpenAI API key for LLM answer synthesis:
```bash
# Windows (PowerShell)
$env:OPENAI_API_KEY="your-sk-key"

# Mac/Linux
export OPENAI_API_KEY="your-sk-key"
```

## Running the App
Start the Streamlit development server:
```bash
streamlit run app.py
```

## Example Questions
Once your PDFs are indexed, try asking:
- What is self-attention?
- How does BERT pretraining work?
- What problem does this paper solve?
- Summarize the main contribution of the uploaded papers.

## Example Output
The assistant provides answers along with a collapsible **View Sources** section containing citations in the format:
`[1] The Attention Is All You Need (Page 3) (L2 Distance: 0.8432)` followed by a preview snippet.

## Future Improvements
- Persistent document library
- Advanced reranking (e.g., Cross-Encoders)
- Hybrid search (BM25 + Dense)
- Export chat functionality
- Deploy to cloud (Streamlit Community Cloud or AWS)
