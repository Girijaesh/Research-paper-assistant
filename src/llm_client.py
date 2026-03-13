import os
from typing import List, Dict
from openai import OpenAI
from src.utils import get_env_variable

def _format_context(retrieved_chunks: List[Dict]) -> str:
    """
    Formats the retrieved chunks into a single string context.
    """
    context_parts = []
    for i, chunk in enumerate(retrieved_chunks):
        source = f"Source ({chunk['file_name']}, Page {chunk['page_number']})"
        context_parts.append(f"[{i + 1}] {source}:\n{chunk['text']}")
    
    return "\n\n".join(context_parts)

def generate_answer_with_llm(question: str, retrieved_chunks: List[Dict]) -> str:
    """
    Generates an answer using an OpenAI-compatible API.
    Assumes OPENAI_API_KEY is available in the environment.
    """
    api_key = get_env_variable("OPENAI_API_KEY")
    base_url = get_env_variable("OPENAI_BASE_URL")
    model_name = get_env_variable("OPENAI_MODEL", "gpt-3.5-turbo")
    
    if not api_key:
        return generate_fallback_answer(question, retrieved_chunks)
        
    try:
        # Initialize client with optional base_url
        client_kwargs = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url
            
        client = OpenAI(**client_kwargs)
        
        context = _format_context(retrieved_chunks)
        
        system_prompt = (
            "You are a helpful Research Paper QA Assistant. "
            "Use the provided context chunks from research papers to answer the user's question. "
            "If the answer cannot be found in the context, state that clearly instead of guessing. "
            "Always cite your sources using the [number] format corresponding to the chunks."
        )
        
        user_prompt = f"Context:\n{context}\n\nQuestion:\n{question}"
        
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.0
        )
        return response.choices[0].message.content
        
    except Exception as e:
        print(f"Error calling LLM API: {e}")
        return generate_fallback_answer(question, retrieved_chunks)

def generate_fallback_answer(question: str, retrieved_chunks: List[Dict]) -> str:
    """
    Fallback method when no LLM API key is available or an API error occurs.
    Simply summarizes the top retrieved chunks and clearly labels the source.
    """
    if not retrieved_chunks:
        return "No relevant context found to answer the question."
        
    answer_parts = [
        "**[Fallback Mode]** No LLM API key detected. Here are the most relevant excerpts "
        "from your uploaded papers based on your question:\n"
    ]
    
    for i, chunk in enumerate(retrieved_chunks):
        file_name = chunk.get("file_name", "Unknown File")
        page = chunk.get("page_number", "?")
        text = chunk.get("text", "")
        # Preview a snippet if too long
        preview = text[:300] + "..." if len(text) > 300 else text
        
        answer_parts.append(
            f"**Excerpt {i + 1}** from *{file_name} (Page {page})*:\n"
            f"> {preview}"
        )
        
    return "\n\n".join(answer_parts)
