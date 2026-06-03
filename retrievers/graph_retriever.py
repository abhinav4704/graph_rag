"""
retrieval.py
============

Local search for a GraphRAG pipeline.

Flow
----
    Query
      -> EntityLinker      entity linking (canonical names + aliases,
                           with score threshold)
      -> GraphRetriever    2-hop Neo4j subgraph traversal
      -> ChunkStore        fetch chunk texts by id
      -> re-rank           score chunks against query, return top-K
      -> LocalSearchResult

The EntityLinker consumes the resolved_entities output of entity_resolution.py
directly, so aliases are automatically included and every match maps to a
canonical entity name.

Usage
-----
    from retrieval import EntityLinker, GraphRetriever, ChunkStore, local_search

    linker   = EntityLinker.from_resolved(resolved_entities)
    store    = ChunkStore("data/chunks.json")
    retriever = GraphRetriever(neo4j_driver)

    result = local_search("What is Sony's CSR spending on education?",
                          linker, retriever, store)

    for chunk in result.chunks:
        print(chunk["chunk_text"])
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

# ------------------------------------------------------------------
# Re-use the same model the entity resolver uses. Centralise the
# name here so a one-line change swaps it everywhere.
# ------------------------------------------------------------------
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"

# Minimum cosine similarity for an entity to be considered a match.
# Queries that don't resemble any entity will link to zero entities
# rather than pulling in unrelated subgraphs.
ENTITY_LINK_THRESHOLD: float = 0.40

# After subgraph traversal, keep at most this many chunks (ranked by
# relevance to the query).
DEFAULT_TOP_CHUNKS: int = 10

# How many entities to link per query. 3 is a reasonable default for
# focused questions; raise to 5-6 for broad questions.
DEFAULT_TOP_ENTITIES: int = 3


# ============================================================
# ENTITY LINKER
# ============================================================
class EntityLinker:
    """
    Embeds entity names + aliases and links a free-text query to the
    closest canonical entity names.

    Build from a resolved_entities list (output of entity_resolution.py):

        linker = EntityLinker.from_resolved(resolved_entities, model_name=...)

    Or from a plain list of strings (fallback / testing):

        linker = EntityLinker(["Sony India Private Limited", "CSR Committee"])
    """

    def __init__(
        self,
        canonical_names: Sequence[str],
        index_names: Sequence[str],         # one entry per embedding (includes aliases)
        index_to_canonical: Sequence[str],  # parallel to index_names -> canonical
        model: SentenceTransformer,
    ) -> None:
        self.canonical_names = list(canonical_names)
        self._index_names = list(index_names)
        self._index_to_canonical = list(index_to_canonical)
        self._model = model

        # Pre-encode all indexed names (names + aliases).
        self._embeddings: np.ndarray = self._model.encode(
            self._index_names,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

    # --------------------------------------------------------
    # Constructors
    # --------------------------------------------------------
    @classmethod
    def from_resolved(
        cls,
        resolved_entities: List[Dict[str, Any]],
        model_name: str = DEFAULT_MODEL,
        model: Optional[SentenceTransformer] = None,
    ) -> "EntityLinker":
        """
        Build from the output of entity_resolution.resolve_entities().

        Each entity's canonical name AND all its aliases are indexed.
        Every hit maps back to the canonical name.
        """
        m = model or SentenceTransformer(model_name)
        index_names: List[str] = []
        index_to_canonical: List[str] = []
        canonical_names: List[str] = []

        for ent in resolved_entities:
            canon = ent.get("name", "")
            if not canon:
                continue
            canonical_names.append(canon)
            index_names.append(canon)
            index_to_canonical.append(canon)
            for alias in ent.get("aliases", []) or []:
                if alias and alias != canon:
                    index_names.append(alias)
                    index_to_canonical.append(canon)

        return cls(canonical_names, index_names, index_to_canonical, m)

    @classmethod
    def from_names(
        cls,
        entity_names: Sequence[str],
        model_name: str = DEFAULT_MODEL,
        model: Optional[SentenceTransformer] = None,
    ) -> "EntityLinker":
        """Build from a plain list of canonical names (no alias support)."""
        m = model or SentenceTransformer(model_name)
        return cls(
            list(entity_names), list(entity_names),
            list(entity_names), m
        )

    # --------------------------------------------------------
    # Linking
    # --------------------------------------------------------
    def encode_query(self, query: str) -> np.ndarray:
        return self._model.encode(
            [query], normalize_embeddings=True,
            show_progress_bar=False, convert_to_numpy=True,
        )

    def link(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_ENTITIES,
        threshold: float = ENTITY_LINK_THRESHOLD,
    ) -> List[Tuple[str, float]]:
        """
        Return up to top_k (canonical_name, score) pairs with score >= threshold.
        Returns an empty list when no entity is close enough to the query.
        """
        query_emb = self.encode_query(query)
        scores: np.ndarray = (query_emb @ self._embeddings.T)[0]

        # Deduplicate by canonical name: keep the highest score per canonical.
        best: Dict[str, float] = {}
        for idx in np.argsort(scores)[::-1]:
            canon = self._index_to_canonical[idx]
            s = float(scores[idx])
            if s < threshold:
                break  # sorted descending; nothing below can qualify
            if canon not in best:
                best[canon] = s
            if len(best) >= top_k:
                break

        return sorted(best.items(), key=lambda kv: -kv[1])

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Encode a batch of texts for downstream chunk re-ranking."""
        return self._model.encode(
            list(texts), normalize_embeddings=True,
            show_progress_bar=False, convert_to_numpy=True,
        )


# ============================================================
# GRAPH RETRIEVER (Neo4j)
# ============================================================
class GraphRetriever:
    """
    Retrieves chunk IDs from the Neo4j knowledge graph for a given entity.

    The graph is expected to store chunk_ids as a list property on
    relationships (written by triple_extraction.py).
    """

    # 1-hop: direct relationships from the entity node.
    # 2-hop: one step further. Split into two explicit queries so each
    #        relationship variable is a single relationship (not a list),
    #        making property access straightforward.
    _HOP1_CYPHER = """
        MATCH (n {name: $name})-[r]-(m)
        RETURN r.chunk_ids AS chunk_ids, r.page_nos AS page_nos,
               type(r) AS rel_type, m.name AS neighbor
    """

    _HOP2_CYPHER = """
        MATCH (n {name: $name})-[r1]-(m)-[r2]-(p)
        WHERE p.name <> $name
        RETURN r2.chunk_ids AS chunk_ids, r2.page_nos AS page_nos,
               type(r2) AS rel_type, p.name AS neighbor
        LIMIT 200
    """

    def __init__(self, driver: Any) -> None:
        self._driver = driver

    def chunk_ids_for_entity(
        self, entity_name: str, hops: int = 2
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        """
        Return (chunk_ids, path_metadata) for an entity.

        path_metadata is a list of dicts with neighbor/rel_type/page_nos
        useful for debugging which paths contributed.
        """
        chunk_ids: set = set()
        metadata: List[Dict[str, Any]] = []

        with self._driver.session() as session:
            # Hop 1
            for record in session.run(self._HOP1_CYPHER, name=entity_name):
                ids = record["chunk_ids"] or []
                chunk_ids.update(ids)
                metadata.append({
                    "source": entity_name,
                    "neighbor": record["neighbor"],
                    "rel_type": record["rel_type"],
                    "page_nos": record["page_nos"] or [],
                    "hop": 1,
                })

            # Hop 2 (optional)
            if hops >= 2:
                for record in session.run(self._HOP2_CYPHER, name=entity_name):
                    ids = record["chunk_ids"] or []
                    chunk_ids.update(ids)
                    metadata.append({
                        "source": entity_name,
                        "neighbor": record["neighbor"],
                        "rel_type": record["rel_type"],
                        "page_nos": record["page_nos"] or [],
                        "hop": 2,
                    })

        return list(chunk_ids), metadata


# ============================================================
# CHUNK STORE
# ============================================================
class ChunkStore:
    """Loads a chunks.json file and provides fast lookup by chunk_id."""

    def __init__(self, chunks_path: str) -> None:
        with open(chunks_path, "r", encoding="utf-8") as fh:
            chunks = json.load(fh)
        self._lookup: Dict[str, Dict[str, Any]] = {
            c["chunk_id"]: c for c in chunks
        }

    def get(self, chunk_ids: Sequence[str]) -> List[Dict[str, Any]]:
        """Return chunk dicts for the given ids (missing ids silently skipped)."""
        return [self._lookup[cid] for cid in chunk_ids if cid in self._lookup]


# ============================================================
# LOCAL SEARCH RESULT
# ============================================================
@dataclass
class LocalSearchResult:
    query: str
    linked_entities: List[Tuple[str, float]]   # (canonical_name, link_score)
    chunk_ids: List[str]                        # all ids from subgraph
    chunks: List[Dict[str, Any]]               # re-ranked, top-K
    chunk_scores: List[float]                   # parallel to chunks
    path_metadata: List[Dict[str, Any]] = field(default_factory=list)

    def context_text(self, separator: str = "\n\n---\n\n") -> str:
        """Convenience: join chunk texts for an LLM context window."""
        return separator.join(
            c.get("chunk_text", "") for c in self.chunks
        )


# ============================================================
# LOCAL SEARCH
# ============================================================
def local_search(
    query: str,
    linker: EntityLinker,
    retriever: GraphRetriever,
    store: ChunkStore,
    top_entities: int = DEFAULT_TOP_ENTITIES,
    entity_threshold: float = ENTITY_LINK_THRESHOLD,
    top_chunks: int = DEFAULT_TOP_CHUNKS,
    hops: int = 2,
) -> LocalSearchResult:
    """
    Full local search pipeline:

        query -> entity linking -> subgraph traversal ->
        chunk fetch -> chunk re-ranking -> LocalSearchResult

    Returns an empty result (with explanation) when no entity clears
    the linking threshold, rather than returning noisy results.
    """
    # 1. Entity linking
    linked_entities = linker.link(query, top_k=top_entities, threshold=entity_threshold)

    if not linked_entities:
        return LocalSearchResult(
            query=query, linked_entities=[], chunk_ids=[], chunks=[], chunk_scores=[]
        )

    # 2. Graph traversal
    all_chunk_ids: set = set()
    all_metadata: List[Dict[str, Any]] = []

    for entity_name, _ in linked_entities:
        cids, meta = retriever.chunk_ids_for_entity(entity_name, hops=hops)
        all_chunk_ids.update(cids)
        all_metadata.extend(meta)

    if not all_chunk_ids:
        return LocalSearchResult(
            query=query, linked_entities=linked_entities,
            chunk_ids=[], chunks=[], chunk_scores=[]
        )

    # 3. Chunk fetch
    candidate_chunks = store.get(list(all_chunk_ids))

    if not candidate_chunks:
        return LocalSearchResult(
            query=query, linked_entities=linked_entities,
            chunk_ids=list(all_chunk_ids), chunks=[], chunk_scores=[]
        )

    # 4. Re-rank: score each candidate chunk against the query.
    #    Reuse the linker's model to avoid loading a second encoder.
    chunk_texts = [c.get("chunk_text", "") for c in candidate_chunks]
    query_emb = linker.encode_query(query)                      # (1, D)
    chunk_embs = linker.encode_texts(chunk_texts)               # (N, D)
    raw_scores: np.ndarray = (query_emb @ chunk_embs.T)[0]      # (N,)

    top_idx = np.argsort(raw_scores)[::-1][:top_chunks]
    ranked_chunks = [candidate_chunks[i] for i in top_idx]
    ranked_scores = [float(raw_scores[i]) for i in top_idx]

    return LocalSearchResult(
        query=query,
        linked_entities=linked_entities,
        chunk_ids=list(all_chunk_ids),
        chunks=ranked_chunks,
        chunk_scores=ranked_scores,
        path_metadata=all_metadata,
    )