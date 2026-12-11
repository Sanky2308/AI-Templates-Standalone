import json
import os
import time
import numpy as np
import cohere
from typing import List, Dict, Any, Tuple
from langchain_text_splitters import RecursiveCharacterTextSplitter

class CohereNumpyRAG:
    """
    A modularized RAG implementation that uses NumPy for local vector search,
    avoiding the need for a persistent vector database during prototyping.
    """
    def __init__(self, api_key: str = None, 
                 embed_model: str = "embed-english-v3.0", 
                 rerank_model: str = "rerank-english-v3.0", 
                 chat_model: str = "command-r-plus-08-2024"):
        
        # Initialise the Cohere V2 client
        self.client = cohere.ClientV2(api_key or os.getenv('COHERE_API_KEY'))
        
        self.embed_model = embed_model
        self.rerank_model = rerank_model
        self.chat_model = chat_model
        
        self.chunks: List[Dict[str, Any]] = []
        self.doc_embeddings: np.ndarray = None

    def load_and_chunk(self, json_path: str, chunk_size: int = 800, chunk_overlap: int = 200):
        """Loads parsed blocks from a JSON file and applies recursive character splitting."""
        with open(json_path, 'r') as f:
            blocks = json.load(f)

        splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.chunks = []
        
        for b in blocks:
            if b.get("type") == "text":
                for sub in splitter.split_text(b.get("content", "").strip()):
                    if sub.strip(): 
                        self.chunks.append({"text": sub.strip(), "page_number": b.get("page_number")})
            elif b.get("type") == "table":
                self.chunks.append({"text": b.get("content", ""), "page_number": b.get("page_number")})
                
        print(f"Loaded and generated {len(self.chunks)} chunks.")

    def embed_documents(self, batch_size: int = 96):
        """Embeds all chunks in batches and normalizes the vectors for cosine similarity."""
        if not self.chunks:
            raise ValueError("No chunks to embed. Call load_and_chunk() first.")
            
        print(f"Embedding {len(self.chunks)} chunks in batches of {batch_size}...")
        chunk_texts = [c["text"] for c in self.chunks]
        all_embeddings = []

        for i in range(0, len(chunk_texts), batch_size):
            batch = chunk_texts[i : i + batch_size]
            for attempt in range(4):
                try:
                    embed_response = self.client.embed(
                        model=self.embed_model,
                        texts=batch,
                        input_type="search_document",
                        embedding_types=["float"]
                    )
                    all_embeddings.extend(embed_response.embeddings.float)
                    print(f"  - Embedded batch {i // batch_size + 1} ({len(batch)} chunks)")
                    break
                except Exception as e:
                    if "429" in str(e) and attempt < 3:
                        print("Cohere rate limit hit, sleeping for 60s...")
                        time.sleep(60)
                    else:
                        raise e

        # Convert to numpy array and normalize for dot-product cosine similarity
        self.doc_embeddings = np.array(all_embeddings, dtype=np.float32)
        self.doc_embeddings = self.doc_embeddings / (np.linalg.norm(self.doc_embeddings, axis=1, keepdims=True) + 1e-10)
        print(f"Successfully embedded all chunks. Shape: {self.doc_embeddings.shape}")

    def retrieve(self, question: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """Embeds the query and performs a local vector search using NumPy dot product."""
        if self.doc_embeddings is None:
            raise ValueError("Documents are not embedded yet. Call embed_documents() first.")
            
        query_response = self.client.embed(
            model=self.embed_model,
            texts=[question],
            input_type="search_query",
            embedding_types=["float"]
        )
        
        # Normalize query embedding
        query_embedding = np.array(query_response.embeddings.float[0], dtype=np.float32)
        query_embedding = query_embedding / (np.linalg.norm(query_embedding) + 1e-10)

        # Calculate Cosine Similarity (dot product on normalized vectors)
        scores = self.doc_embeddings @ query_embedding
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        return [self.chunks[i] for i in top_indices]

    def rerank(self, question: str, candidates: List[Dict[str, Any]], top_n: int = 3) -> List[Dict[str, Any]]:
        """Uses Cohere's Rerank model to re-order the retrieved candidates."""
        print(f"Reranking top {len(candidates)} candidates down to {top_n}...")
        rerank_response = self.client.rerank(
            model=self.rerank_model,
            query=question,
            documents=[c["text"] for c in candidates],
            top_n=top_n
        )
        # Extract the final reranked chunks based on the returned indices
        return [candidates[r.index] for r in rerank_response.results]

    def generate(self, question: str, context_chunks: List[Dict[str, Any]], temperature: float = 0.0) -> Tuple[str, Dict[str, int]]:
        """Passes the reranked documents to the LLM to generate an answer with citations."""
        print("Generating final answer...")
        
        # Format chunks as expected by the Cohere Chat API (list of dicts with 'data' payload)
        documents = [
            {"data": {"snippet": c["text"], "title": f"Page {c.get('page_number', '?')}"}} 
            for c in context_chunks
        ]

        chat_response = self.client.chat(
            model=self.chat_model,
            messages=[{"role": "user", "content": question}],
            documents=documents,
            temperature=temperature
        )
        
        # Extract token usage
        in_tokens = chat_response.usage.billed_units.input_tokens or 0
        out_tokens = chat_response.usage.billed_units.output_tokens or 0
        token_usage = {
            "input": in_tokens,
            "output": out_tokens,
            "total": in_tokens + out_tokens
        }
        
        return chat_response.message.content[0].text, token_usage
        
    def query(self, question: str, top_k: int = 10, top_n: int = 3) -> str:
        """End-to-end pipeline: Retrieve -> Rerank -> Generate."""
        candidates = self.retrieve(question, top_k=top_k)
        reranked = self.rerank(question, candidates, top_n=top_n)
        answer, usage = self.generate(question, reranked)
        
        print("\n--- Token Utilization (Chat Only) ---")
        print(f"Input Tokens Utilized: {usage['input']}")
        print(f"Output Tokens Utilized: {usage['output']}")
        print(f"Total Chat Tokens Billed: {usage['total']}")
        print("\n--- Answer ---")
        print(answer)
        
        return answer
