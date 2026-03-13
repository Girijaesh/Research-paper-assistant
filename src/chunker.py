from typing import List, Dict

def chunk_documents(documents: List[Dict], chunk_size: int = 800, overlap: int = 150) -> List[Dict]:
    """
    Splits text from document pages into defined chunks with overlap.
    Maintains metadata like file name and page number.
    """
    chunks = []
    chunk_id_counter = 0
    
    for doc in documents:
        text = doc["text"]
        text_length = len(text)
        
        start = 0
        while start < text_length:
            end = min(start + chunk_size, text_length)
            
            # Extract the raw chunk
            chunk_text = text[start:end]
            
            # If not at the end, attempt to break on the last space for cleaner chunks
            if end < text_length:
                last_space = chunk_text.rfind(' ')
                if last_space != -1 and last_space > chunk_size // 2:
                    end = start + last_space
                    chunk_text = text[start:end]
            
            if len(chunk_text.strip()) > 10:  # Ignore very small empty chunks
                chunks.append({
                    "chunk_id": chunk_id_counter,
                    "file_name": doc["file_name"],
                    "page_number": doc["page_number"],
                    "text": chunk_text.strip()
                })
                chunk_id_counter += 1
            
            # Move the start forward by (chunk_size - overlap), minus what we trimmed
            step_size = end - start - overlap
            if step_size <= 0:
                step_size = 50 # Fallback step
            start += step_size
            
    return chunks
