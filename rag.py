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
