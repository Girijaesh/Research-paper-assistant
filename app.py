import streamlit as st
import os

# Add src to the module search path indirectly by running from root,
# but we just rely on standard absolute imports from there.
from src.rag_pipeline import build_index_from_uploaded_pdfs, answer_question

# Must be the first Streamlit command
st.set_page_config(
    page_title="Research Paper QA Assistant",
    page_icon="📚",
    layout="wide"
)

# Constants
INDEX_DIR = "artifacts/faiss_index"

# Session State Initialization
if "messages" not in st.session_state:
    st.session_state.messages = []
if "index_built" not in st.session_state:
    st.session_state.index_built = os.path.exists(os.path.join(INDEX_DIR, "index.faiss"))

# -------------------------------------------------------------
# Sidebar
# -------------------------------------------------------------
with st.sidebar:
    st.title("📚 Research Paper QA Assistant")
    st.markdown("Upload your PDFs, index them, and ask questions!")
    
    st.divider()
    
    st.subheader("1. Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF files", 
        type="pdf", 
        accept_multiple_files=True,
        help="Upload multiple research papers or documents."
    )
    
    if uploaded_files:
        st.info(f"{len(uploaded_files)} file(s) uploaded.")
        
    st.subheader("2. Build Index")
    if st.button("Build / Rebuild Index", use_container_width=True):
        if not uploaded_files:
            st.warning("Please upload at least one PDF first.")
        else:
            with st.spinner("Processing documents and generating embeddings..."):
                try:
                    num_chunks = build_index_from_uploaded_pdfs(uploaded_files, artifacts_dir=INDEX_DIR)
                    st.session_state.index_built = True
                    st.success(f"Successfully indexed {len(uploaded_files)} file(s) into {num_chunks} chunks.")
                except Exception as e:
                    st.error(f"Error building index: {e}")
                    
    st.divider()
    
    st.subheader("3. Manage Session")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
            
    with col2:
        if st.button("Reset Index", use_container_width=True, help="Deletes the current vector index"):
            index_path = os.path.join(INDEX_DIR, "index.faiss")
            meta_path = os.path.join(INDEX_DIR, "metadata.pkl")
            if os.path.exists(index_path):
                os.remove(index_path)
            if os.path.exists(meta_path):
                os.remove(meta_path)
            st.session_state.index_built = False
            st.session_state.messages = []
            st.success("Index reset.")
            st.rerun()

    st.divider()
    st.markdown("""
    **Note**: If an `OPENAI_API_KEY` is not present, the app will enter **fallback mode** 
    and output summarized excerpts directly via Python.
    """)

# -------------------------------------------------------------
# Main Chat Interface
# -------------------------------------------------------------
st.title("Chat with your Research Papers 💬")
st.markdown("Ask natural language questions about the documents you've indexed.")

# Display chat messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        
        # Display citations if present
        if "citations" in msg and msg["citations"]:
            with st.expander("View Sources"):
                for idx, chunk in enumerate(msg["citations"]):
                    file_name = chunk.get("file_name", "Unknown File")
                    page = chunk.get("page_number", "?")
                    score = chunk.get("distance", 0.0)
                    
                    st.markdown(f"**[{idx + 1}] {file_name} (Page {page})** *(L2 Distance: {score:.4f})*")
                    
                    # Preview the text
                    text = chunk.get("text", "")
                    st.caption(f"> {text[:300]}..." if len(text) > 300 else f"> {text}")

# Input for new message
if prompt := st.chat_input("Ask a question..."):
    # 1. Check if index exists
    if not st.session_state.index_built:
        st.warning("⚠️ No documents indexed yet. Please upload PDFs and build the index from the sidebar.")
    else:
        # 2. Add user message to state and display
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
            
        # 3. Generate response
        with st.chat_message("assistant"):
            with st.spinner("Searching documents & generating answer..."):
                try:
                    answer, retrieved_chunks = answer_question(prompt, k=5, artifacts_dir=INDEX_DIR)
                    st.markdown(answer)
                    
                    if retrieved_chunks:
                        with st.expander("View Sources"):
                            for idx, chunk in enumerate(retrieved_chunks):
                                file_name = chunk.get("file_name", "Unknown File")
                                page = chunk.get("page_number", "?")
                                score = chunk.get("distance", 0.0)
                                st.markdown(f"**[{idx + 1}] {file_name} (Page {page})** *(L2 Distance: {score:.4f})*")
                                text = chunk.get("text", "")
                                st.caption(f"> {text[:300]}..." if len(text) > 300 else f"> {text}")
                    
                    # Store assistant response and its citations
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": answer,
                        "citations": retrieved_chunks
                    })
                    
                except Exception as e:
                    st.error(f"Error answering question: {e}")
                    print(f"Detailed Error: {e}")
