import fitz  # PyMuPDF
from typing import List, Dict

def extract_text_from_pdf(file_bytes: bytes, file_name: str) -> List[Dict]:
    """
    Extracts text from a uploaded PDF filebytes.
    Returns a list of dictionaries with page details.
    """
    document_pages = []
    
    try:
        # Open the PDF using PyMuPDF directly from bytes
        doc = fitz.open("pdf", file_bytes)
        
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            text = page.get_text("text")
            
            # Basic cleanup: remove extra newlines/spaces
            text = " ".join(text.split())
            
            if text.strip():
                document_pages.append({
                    "file_name": file_name,
                    "page_number": page_num + 1,
                    "text": text
                })
        doc.close()
    except Exception as e:
        print(f"Error extracting text from {file_name}: {e}")
        
    return document_pages

def load_uploaded_pdfs(uploaded_files) -> List[Dict]:
    """
    Process multiple Streamlit UploadedFile objects.
    """
    all_pages = []
    for file in uploaded_files:
        file_bytes = file.read()
        extracted_pages = extract_text_from_pdf(file_bytes, file.name)
        all_pages.extend(extracted_pages)
    return all_pages
