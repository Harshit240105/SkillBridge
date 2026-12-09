from __future__ import annotations

import logging
import os
import uuid
from typing import Any, Optional

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types

from app.jd_parser import create_genai_client, load_project_env
from app.schemas import CodeChunk, JDRequirement

logger = logging.getLogger(__name__)

# Note: gemini-embedding-001 replaces shut-down text-embedding-004.
DEFAULT_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
EMBEDDING_BATCH_SIZE = 50
MAX_EMBED_CHARS = 6000


def _chunk_embedding_text(chunk: CodeChunk) -> str:
    header = (
        f"Repository: {chunk.repo_name} | File: {chunk.file_path} "
        f"| Language: {chunk.language} | Type: {chunk.chunk_type}\n"
    )
    body = chunk.content[:MAX_EMBED_CHARS]
    return f"{header}{body}"


def _chunk_metadata(chunk: CodeChunk) -> dict[str, Any]:
    return {
        "repo_name": chunk.repo_name,
        "file_path": chunk.file_path,
        "start_line": int(chunk.start_line),
        "end_line": int(chunk.end_line),
        "language": chunk.language,
        "github_url": chunk.github_url,
        "chunk_type": chunk.chunk_type,
    }


def _reconstruct_chunk(document: str, metadata: dict[str, Any]) -> CodeChunk:
    return CodeChunk(
        repo_name=str(metadata.get("repo_name", "")),
        file_path=str(metadata.get("file_path", "")),
        start_line=int(metadata.get("start_line", 1)),
        end_line=int(metadata.get("end_line", 1)),
        language=str(metadata.get("language", "text")),
        chunk_type=str(metadata.get("chunk_type", "unknown")),
        content=document,
        github_url=str(metadata.get("github_url", "")),
    )


class CodeVectorIndex:
    """In-memory ChromaDB vector index for repository CodeChunk retrieval."""

    def __init__(
        self,
        chunks: Optional[list[CodeChunk]] = None,
        genai_client: Optional[genai.Client] = None,
        embedding_model: Optional[str] = None,
    ) -> None:
        load_project_env()
        self._chroma = chromadb.Client()
        self._collection_name = f"skillbridge_{uuid.uuid4().hex}"
        self._collection = self._chroma.create_collection(name=self._collection_name)

        if genai_client is not None:
            self._genai_client: Optional[genai.Client] = genai_client
        else:
            api_key = os.getenv("GEMINI_API_KEY", "").strip()
            self._genai_client = create_genai_client(api_key=api_key) if api_key else None

        self._embedding_model = embedding_model or os.getenv(
            "GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL
        )
        self._use_gemini_embeddings = self._genai_client is not None
        self._chunks: list[CodeChunk] = []
        self._chunks_by_id: dict[str, CodeChunk] = {}

        if chunks:
            self.add_chunks(chunks)

    def _reset_collection(self) -> None:
        try:
            self._chroma.delete_collection(name=self._collection_name)
        except Exception:
            pass
        self._collection_name = f"skillbridge_{uuid.uuid4().hex}"
        self._collection = self._chroma.create_collection(name=self._collection_name)

    def _embed_with_gemini(
        self,
        texts: list[str],
        task_type: str,
    ) -> list[list[float]]:
        if self._genai_client is None:
            raise RuntimeError("Gemini client is not configured.")

        vectors: list[list[float]] = []
        for idx in range(0, len(texts), EMBEDDING_BATCH_SIZE):
            batch = texts[idx : idx + EMBEDDING_BATCH_SIZE]
            response = self._genai_client.models.embed_content(
                model=self._embedding_model,
                contents=batch,
                config=types.EmbedContentConfig(task_type=task_type),
            )
            embeddings = getattr(response, "embeddings", None) or []
            if len(embeddings) != len(batch):
                raise RuntimeError("Unexpected embedding count returned by Gemini.")
            for emb in embeddings:
                vectors.append(list(emb.values))
        return vectors

    def _index_with_chroma_default(self, chunks: list[CodeChunk]) -> None:
        ids = [f"chunk-{idx}" for idx in range(len(chunks))]
        documents = [chunk.content for chunk in chunks]
        metadatas = [_chunk_metadata(chunk) for chunk in chunks]
        for idx in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
            end = idx + EMBEDDING_BATCH_SIZE
            self._collection.add(
                ids=ids[idx:end],
                documents=documents[idx:end],
                metadatas=metadatas[idx:end],
            )

    def add_chunks(self, chunks: list[CodeChunk]) -> None:
        """Index CodeChunk items using Gemini embeddings with Chroma default fallback."""
        valid_chunks = [c for c in chunks if c.content and c.content.strip()]
        if not valid_chunks:
            return

        start_offset = len(self._chunks)
        self._chunks.extend(valid_chunks)
        for offset, chunk in enumerate(valid_chunks):
            self._chunks_by_id[f"chunk-{start_offset + offset}"] = chunk

        ids = [f"chunk-{start_offset + offset}" for offset in range(len(valid_chunks))]
        documents = [chunk.content for chunk in valid_chunks]
        metadatas = [_chunk_metadata(chunk) for chunk in valid_chunks]

        if self._use_gemini_embeddings:
            try:
                embed_inputs = [_chunk_embedding_text(chunk) for chunk in valid_chunks]
                embeddings = self._embed_with_gemini(
                    embed_inputs, task_type="RETRIEVAL_DOCUMENT"
                )
                for idx in range(0, len(valid_chunks), EMBEDDING_BATCH_SIZE):
                    end = idx + EMBEDDING_BATCH_SIZE
                    self._collection.add(
                        ids=ids[idx:end],
                        embeddings=embeddings[idx:end],
                        documents=documents[idx:end],
                        metadatas=metadatas[idx:end],
                    )
                return
            except Exception as exc:
                logger.warning(
                    "Gemini embedding failed (%s); falling back to Chroma default embeddings.",
                    exc,
                )
                self._use_gemini_embeddings = False
                # Re-index all accumulated chunks consistently with Chroma default embeddings
                self._reset_collection()
                self._index_with_chroma_default(self._chunks)
                return

        for idx in range(0, len(valid_chunks), EMBEDDING_BATCH_SIZE):
            end = idx + EMBEDDING_BATCH_SIZE
            self._collection.add(
                ids=ids[idx:end],
                documents=documents[idx:end],
                metadatas=metadatas[idx:end],
            )

    def query_skill(self, requirement: JDRequirement, top_k: int = 4) -> list[CodeChunk]:
        """Retrieve the top-k matching CodeChunk items for a JDRequirement."""
        if not self._chunks or top_k <= 0:
            return []

        n_results = min(top_k, len(self._chunks))
        query_text = f"{requirement.skill}: {requirement.description}"

        if self._use_gemini_embeddings:
            try:
                query_vectors = self._embed_with_gemini(
                    [query_text], task_type="RETRIEVAL_QUERY"
                )
                raw = self._collection.query(
                    query_embeddings=query_vectors,
                    n_results=n_results,
                    include=["documents", "metadatas"],
                )
            except Exception as exc:
                logger.warning(
                    "Gemini query embedding failed (%s); rebuilding index with Chroma default embeddings.",
                    exc,
                )
                self._use_gemini_embeddings = False
                self._reset_collection()
                self._index_with_chroma_default(self._chunks)
                raw = self._collection.query(
                    query_texts=[query_text],
                    n_results=n_results,
                    include=["documents", "metadatas"],
                )
        else:
            raw = self._collection.query(
                query_texts=[query_text],
                n_results=n_results,
                include=["documents", "metadatas"],
            )

        ids_batch = (raw.get("ids") or [[]])[0]
        docs_batch = (raw.get("documents") or [[]])[0]
        metas_batch = (raw.get("metadatas") or [[]])[0]

        results: list[CodeChunk] = []
        for idx, doc_id in enumerate(ids_batch):
            if doc_id in self._chunks_by_id:
                results.append(self._chunks_by_id[doc_id])
            else:
                doc = docs_batch[idx] if idx < len(docs_batch) else ""
                meta = metas_batch[idx] if idx < len(metas_batch) else {}
                results.append(_reconstruct_chunk(doc, meta or {}))

        return results
