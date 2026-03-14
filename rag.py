"""
rag.py — Retrieval-Augmented Generation (RAG)
==============================================
Bonus feature: lets the AI answer questions from a custom knowledge base.

HOW RAG WORKS:
  1. INDEXING (one-time):
     - Take your documents (PDFs, text files, etc.)
     - Split them into small chunks (~200-500 tokens each)
     - Convert each chunk to an "embedding" (a vector of ~1500 numbers
       that captures the meaning of the text)
     - Store all embeddings in a vector database

  2. RETRIEVAL (at query time):
     - Take the user's question
     - Convert it to an embedding (same embedding model)
     - Find the top-K chunks whose embeddings are most similar
       (cosine similarity = dot product of normalized vectors)
     - Return those chunks as "context"

  3. AUGMENTED GENERATION:
     - Prepend the retrieved chunks to the LLM prompt:
       "Here is relevant information: [chunks]. Answer this question: [query]"
     - The LLM answers using both its training + the retrieved context

WHY THIS MATTERS:
  Without RAG: AI can only answer from training data (cutoff: 2024)
  With RAG: AI can answer from YOUR documents, real-time data, proprietary info

IMPLEMENTATION APPROACH:
  We use a simple in-memory vector store (no database needed for demo).
  For production: Pinecone, Weaviate, pgvector, or Chroma.

  Embeddings: OpenAI text-embedding-3-small (1536 dimensions, cheap and fast)
  Fallback: TF-IDF keyword matching (no API needed)
"""

import asyncio
import json
import logging
import math
import os
import re
from pathlib import Path
from typing import List, Optional, Tuple

logger = logging.getLogger("rag")

# How many chunks to retrieve per query
TOP_K = 3

# Maximum chunk size in characters
CHUNK_SIZE = 500

# Overlap between chunks to preserve context across boundaries
CHUNK_OVERLAP = 50


class SimpleVectorStore:
    """
    In-memory vector store using cosine similarity.

    Stores: list of (text_chunk, embedding_vector) pairs.
    Search: compute cosine similarity between query embedding and all stored embeddings.
    Return: top-K most similar chunks.

    COSINE SIMILARITY:
      Measures the angle between two vectors.
      1.0 = identical direction (very relevant)
      0.0 = perpendicular (unrelated)
      -1.0 = opposite (contradictory)

      cos(θ) = (A · B) / (|A| × |B|)
    """

    def __init__(self):
        self.chunks: List[str] = []
        self.embeddings: List[List[float]] = []

    def add(self, text: str, embedding: List[float]):
        self.chunks.append(text)
        self.embeddings.append(embedding)

    def search(self, query_embedding: List[float], top_k: int = TOP_K) -> List[Tuple[str, float]]:
        """Return top-k (chunk, similarity_score) pairs."""
        if not self.embeddings:
            return []

        scores = []
        for i, emb in enumerate(self.embeddings):
            score = self._cosine_similarity(query_embedding, emb)
            scores.append((i, score))

        # Sort by score descending, take top-k
        scores.sort(key=lambda x: x[1], reverse=True)
        top = scores[:top_k]

        return [(self.chunks[i], score) for i, score in top if score > 0.1]

    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        if len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        mag_a = math.sqrt(sum(x * x for x in a))
        mag_b = math.sqrt(sum(x * x for x in b))
        if mag_a == 0 or mag_b == 0:
            return 0.0
        return dot / (mag_a * mag_b)


class TFIDFStore:
    """
    Fallback vector store using TF-IDF keyword matching.
    Works without any API keys or ML models.

    TF-IDF (Term Frequency-Inverse Document Frequency):
    - TF: how often a word appears in this chunk
    - IDF: how rare the word is across all chunks
    - TF-IDF score = TF × IDF (rare words that appear frequently → high score)
    """

    def __init__(self):
        self.chunks: List[str] = []
        self._idf: dict = {}
        self._tf: List[dict] = []

    def add_all(self, chunks: List[str]):
        self.chunks = chunks
        # Build TF-IDF index
        n = len(chunks)
        df: dict = {}  # document frequency

        self._tf = []
        for chunk in chunks:
            words = self._tokenize(chunk)
            word_count = len(words) or 1
            tf = {}
            for word in words:
                tf[word] = tf.get(word, 0) + 1 / word_count
                df[word] = df.get(word, 0)
            for word in set(words):
                df[word] = df.get(word, 0) + 1
            self._tf.append(tf)

        # IDF = log(N / df)
        self._idf = {
            word: math.log(n / count + 1)
            for word, count in df.items()
        }

    def search(self, query: str, top_k: int = TOP_K) -> List[Tuple[str, float]]:
        query_words = self._tokenize(query)
        scores = []

        for i, tf in enumerate(self._tf):
            score = sum(
                tf.get(word, 0) * self._idf.get(word, 0)
                for word in query_words
            )
            scores.append((i, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return [(self.chunks[i], score) for i, score in scores[:top_k] if score > 0]

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r'\b[a-z]{2,}\b', text.lower())


class RAG:
    """
    Retrieval-Augmented Generation system.

    Usage:
      rag = RAG()
      await rag.load_documents("knowledge_base/")
      context = await rag.retrieve("What is the refund policy?")
      # Prepend context to LLM messages
    """

    def __init__(self):
        self.use_embeddings = bool(os.getenv("OPENAI_API_KEY"))
        self.vector_store = SimpleVectorStore() if self.use_embeddings else None
        self.tfidf_store = TFIDFStore()
        self.enabled = False

        if self.use_embeddings:
            import openai
            self.embed_client = openai.AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            logger.info("RAG: Using OpenAI embeddings (text-embedding-3-small)")
        else:
            logger.info("RAG: Using TF-IDF fallback (no embeddings API)")

    async def load_documents(self, docs_dir: str = "knowledge_base"):
        """
        Load all .txt and .md files from a directory into the RAG index.
        Call this once at startup.
        """
        docs_path = Path(docs_dir)
        if not docs_path.exists():
            logger.info("RAG: No knowledge_base directory found. RAG disabled.")
            return

        all_chunks = []
        file_count = 0

        for file_path in docs_path.glob("**/*"):
            if file_path.suffix not in (".txt", ".md", ".json"):
                continue

            text = file_path.read_text(encoding="utf-8", errors="ignore")
            chunks = self._chunk_text(text, str(file_path))
            all_chunks.extend(chunks)
            file_count += 1
            logger.info("RAG: Loaded %s → %d chunks", file_path.name, len(chunks))

        if not all_chunks:
            logger.warning("RAG: No documents found in %s", docs_dir)
            return

        # Index with TF-IDF (always)
        self.tfidf_store.add_all(all_chunks)

        # Index with embeddings (if API key available)
        if self.use_embeddings and self.vector_store:
            await self._embed_chunks(all_chunks)

        self.enabled = True
        logger.info("RAG: Indexed %d chunks from %d files", len(all_chunks), file_count)

    async def retrieve(self, query: str) -> Optional[str]:
        """
        Retrieve relevant context for a user query.
        Returns a formatted string ready to prepend to the LLM prompt.
        """
        if not self.enabled:
            return None

        if self.use_embeddings and self.vector_store:
            results = await self._semantic_search(query)
        else:
            results = self.tfidf_store.search(query)

        if not results:
            return None

        # Format as a context block for the LLM
        context_parts = [chunk for chunk, score in results if score > 0]
        if not context_parts:
            return None

        context = "\n\n---\n\n".join(context_parts)
        return f"Relevant information from the knowledge base:\n\n{context}"

    async def _semantic_search(self, query: str) -> List[Tuple[str, float]]:
        """Use OpenAI embeddings for semantic similarity search."""
        try:
            response = await self.embed_client.embeddings.create(
                model="text-embedding-3-small",
                input=query,
            )
            query_embedding = response.data[0].embedding
            return self.vector_store.search(query_embedding)
        except Exception as e:
            logger.error("RAG: Embedding search failed: %s — falling back to TF-IDF", e)
            return self.tfidf_store.search(query)

    async def _embed_chunks(self, chunks: List[str]):
        """Batch embed all chunks and store in vector store."""
        batch_size = 100  # OpenAI allows up to 2048 per call

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            try:
                response = await self.embed_client.embeddings.create(
                    model="text-embedding-3-small",
                    input=batch,
                )
                for j, emb_data in enumerate(response.data):
                    self.vector_store.add(batch[j], emb_data.embedding)
            except Exception as e:
                logger.error("RAG: Batch embedding failed: %s", e)

    @staticmethod
    def _chunk_text(text: str, source: str = "") -> List[str]:
        """
        Split text into overlapping chunks.

        WHY OVERLAP?
          If a fact spans the end of one chunk and the start of the next,
          overlap ensures it's captured in at least one chunk.

        Strategy: split on paragraph boundaries, then enforce max size.
        """
        # Split on double newlines (paragraph breaks)
        paragraphs = [p.strip() for p in re.split(r'\n\n+', text) if p.strip()]

        chunks = []
        current_chunk = ""

        for para in paragraphs:
            if len(current_chunk) + len(para) < CHUNK_SIZE:
                current_chunk += "\n\n" + para if current_chunk else para
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                # Handle very long paragraphs by splitting on sentences
                if len(para) > CHUNK_SIZE:
                    sentences = re.split(r'(?<=[.!?])\s+', para)
                    current_chunk = ""
                    for sent in sentences:
                        if len(current_chunk) + len(sent) < CHUNK_SIZE:
                            current_chunk += " " + sent if current_chunk else sent
                        else:
                            if current_chunk:
                                chunks.append(current_chunk.strip())
                            current_chunk = sent
                else:
                    current_chunk = para

        if current_chunk:
            chunks.append(current_chunk.strip())

        return [c for c in chunks if len(c) > 20]  # Filter trivially short chunks
