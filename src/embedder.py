from sentence_transformers import SentenceTransformer
from typing import List
import numpy as np

# Cache the model instance so we don't reload it multiple times in the Streamlit app
_model_instance = None

def load_embedding_model(model_name: str = 'all-MiniLM-L6-v2') -> SentenceTransformer:
    """
    Loads and caches the SentenceTransformer model.
    """
    global _model_instance
    if _model_instance is None:
        _model_instance = SentenceTransformer(model_name)
    return _model_instance

def embed_texts(texts: List[str], model: SentenceTransformer) -> np.ndarray:
    """
    Generates embeddings for a list of texts.
    """
    return model.encode(texts, show_progress_bar=False, convert_to_numpy=True)

def embed_query(query: str, model: SentenceTransformer) -> np.ndarray:
    """
    Generates embedding for a single query.
    Returns a 2D numpy array for FAISS compatibility.
    """
    embedding = model.encode([query], show_progress_bar=False, convert_to_numpy=True)
    return embedding
