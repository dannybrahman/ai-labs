"""RAG building blocks (Listings 5.1-5.5): embed, chunk, retrieve.

Why: tool results (web pages, files) are often far larger than what the model needs.
Chunk the text, embed the chunks, and keep only the ones closest to the query.
Embeddings use the OpenAI client directly (as in the book), so the eval CLI's
cost tracker, which hooks LiteLLM, does not see them.
"""

import numpy as np
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity


def get_embeddings(texts, model="text-embedding-3-small") -> np.ndarray:
    """Text (or list of texts) -> array of shape (n_texts, embedding_dim)."""
    client = OpenAI()
    if isinstance(texts, str):
        texts = [texts]
    response = client.embeddings.create(input=texts, model=model)
    return np.array([item.embedding for item in response.data])


def fixed_length_chunking(text, chunk_size=500, overlap=50) -> list[str]:
    """Split text into chunks of `chunk_size` characters; consecutive chunks share `overlap`
    characters so a sentence cut at a boundary still appears whole in one of them."""
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= overlap < chunk_size")
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap if end < len(text) else end
    return chunks


def vector_search(query, chunks, chunk_embeddings, top_k=3) -> list:
    """Return the top_k chunks by cosine similarity to the query, most similar first."""
    query_embedding = get_embeddings(query)
    similarities = cosine_similarity(query_embedding, chunk_embeddings)[0]
    top_indices = similarities.argsort()[::-1][:top_k]
    return [{"chunk": chunks[idx], "similarity": similarities[idx]} for idx in top_indices]
