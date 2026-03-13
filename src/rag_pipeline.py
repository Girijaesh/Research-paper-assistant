import os
from typing import List, Dict, Tuple
from src.pdf_loader import load_uploaded_pdfs
from src.chunker import chunk_documents
from src.embedder import load_embedding_model, embed_texts, embed_query
from src.vector_store import build_faiss_index, save_index, load_index, search_index
from src.llm_client import generate_answer_with_llm

def build_index_from_uploaded_pdfs(uploaded_files, artifacts_dir: str = "artifacts/faiss_index") -> int:
    """
    Reads PDFs, chunks them, generates embeddings, and builds/saves the FAISS index.
    Returns the number of chunks indexed.
    """
    if not uploaded_files:
        return 0
        
    # 1. Load PDFs
    documents = load_uploaded_pdfs(uploaded_files)
    if not documents:
        raise ValueError("Could not extract any text from the provided PDFs.")
        
    # 2. Chunk Texts
    chunks = chunk_documents(documents)
    if not chunks:
        raise ValueError("Text extracted but resulted in no useful chunks.")
        
    # 3. Generate Embeddings
    model = load_embedding_model()
    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts, model)
    
    # 4. Build and Save Index
    index = build_faiss_index(embeddings)
    save_index(index, chunks, artifacts_dir)
    
    return len(chunks)

def answer_question(question: str, k: int = 5, artifacts_dir: str = "artifacts/faiss_index") -> Tuple[str, List[Dict]]:
    """
    Given a question, retrieves the most relevant chunks and generates an answer.
    Returns the answer and the metadata of the retrieved chunks.
    """
    # 1. Load Index
    index, metadata = load_index(artifacts_dir)
    if index is None or metadata is None:
        raise ValueError("Index not found. Please upload documents and build the index first.")
        
    # 2. Embed Query
    model = load_embedding_model()
    query_emb = embed_query(question, model)
    
    # 3. Retrieve Top-K Chunks
    retrieved_chunks = search_index(index, query_emb, metadata, k=k)
    
    # 4. Generate Answer
    answer = generate_answer_with_llm(question, retrieved_chunks)
    
    return answer, retrieved_chunks
