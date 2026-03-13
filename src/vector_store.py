import faiss
import numpy as np
import pickle
import os
from typing import List, Dict, Tuple

def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatL2:
    """
    Builds a FAISS L2 index from the given embeddings.
    """
    if len(embeddings) == 0:
        raise ValueError("Cannot build index with empty embeddings")
        
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index

def save_index(index: faiss.Index, metadata: List[Dict], dir_path: str):
    """
    Saves the FAISS index and chunk metadata to disk.
    """
    os.makedirs(dir_path, exist_ok=True)
    
    index_path = os.path.join(dir_path, "index.faiss")
    metadata_path = os.path.join(dir_path, "metadata.pkl")
    
    faiss.write_index(index, index_path)
    with open(metadata_path, "wb") as f:
        pickle.dump(metadata, f)

def load_index(dir_path: str) -> Tuple[faiss.Index, List[Dict]]:
    """
    Loads the FAISS index and metadata from disk.
    Returns None, None if the files don't exist.
    """
    index_path = os.path.join(dir_path, "index.faiss")
    metadata_path = os.path.join(dir_path, "metadata.pkl")
    
    if not os.path.exists(index_path) or not os.path.exists(metadata_path):
        return None, None
        
    try:
        index = faiss.read_index(index_path)
        with open(metadata_path, "rb") as f:
            metadata = pickle.load(f)
        return index, metadata
    except Exception as e:
        print(f"Error loading index from {dir_path}: {e}")
        return None, None

def search_index(index: faiss.Index, query_embedding: np.ndarray, metadata: List[Dict], k: int = 5) -> List[Dict]:
    """
    Searches the FAISS index for the top-k nearest neighbors.
    Returns a list of metadata dictionaries corresponding to the retrieved chunks.
    """
    if index.ntotal == 0:
        return []
        
    # FAISS search expects a 2D array
    distances, indices = index.search(query_embedding, k)
    
    results = []
    for i, idx in enumerate(indices[0]):
        # idx can be -1 if not enough results are found
        if idx != -1 and idx < len(metadata):
            chunk_data = metadata[idx].copy()
            chunk_data["distance"] = float(distances[0][i])
            results.append(chunk_data)
            
    return results
