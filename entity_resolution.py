"""
entity_resolution.py
=====================

Aggressive, deterministic entity resolution for a GraphRAG pipeline.

Pipeline
--------
    Load Graph
      -> Normalize Names
      -> Remove Generic Entities
      -> Exact Match Merge
      -> Candidate Generation        (blocking; avoids O(n^2))
      -> Similarity Scoring          (embedding + fuzz + acronym)
      -> Union-Find Clustering
      -> Canonical Entity Selection
      -> Relationship Rewriting
      -> Return Resolved Graph

Public API
----------
    resolve_entities(graph=None, graph_path="data/raw_graph.json", model=None)

Design notes
------------
* No hardcoded domain aliases, no LLM calls, no Neo4j, no NetworkX.
* Embeddings use sentence-transformers ``BAAI/bge-small-en-v1.5`` when
  available. If the library/model can't be loaded the module degrades
  gracefully: the embedding weight is folded into the fuzz weight so the
  pipeline still runs (and stays deterministic).
* "Aggressive" levers (see README block at bottom of file):
    1. Candidate generation ORs three cheap signals, so very few true
       duplicates are ever filtered out before scoring.
    2. An exact acronym <-> expansion match (e.g. ``CSR`` vs
       ``Corporate Social Responsibility``) force-merges, bypassing the
       numeric threshold, because that signal is essentially certain.
    3. ``token_set_ratio`` rewards subset names ("Tata Motors" subset of
       "Tata Motors Limited"), so prefix/suffix variants cluster readily.
  To merge even more aggressively, lower ``MATCH_THRESHOLD`` (0.82-0.85
  is a good aggressive band). It is read live from module scope, so
  ``entity_resolution.MATCH_THRESHOLD = 0.84`` before calling works.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    from rapidfuzz import fuzz as _fuzz
except ImportError as exc:  # pragma: no cover - dependency guard
    raise ImportError(
        "entity_resolution requires rapidfuzz: pip install rapidfuzz"
    ) from exc


# --------------------------------------------------------------------------- #
# Tunable constants (configurable threshold lives here)
# --------------------------------------------------------------------------- #
MATCH_THRESHOLD: float = 0.90

FUZZ_CANDIDATE_THRESHOLD: int = 75   # RapidFuzz token_set_ratio gate
MIN_TOKEN_OVERLAP: int = 2           # shared normalized tokens to be a candidate

EMBEDDING_MODEL_NAME: str = "BAAI/bge-small-en-v1.5"

WEIGHT_EMBEDDING: float = 0.5
WEIGHT_FUZZ: float = 0.4
WEIGHT_ACRONYM: float = 0.1

# Words ignored when tokenizing / building acronyms.
_STOPWORDS: Set[str] = {
    "the", "of", "and", "for", "a", "an", "to", "in", "on", "at",
    "by", "with", "as", "or", "&",
}

# Entities whose *entire* normalized name is one of these are dropped.
# Only full-name matches are removed, so "Prime Minister CARES Fund" is safe
# even though "fund" appears here. No domain-specific names are hardcoded.
_GENERIC_ENTITIES: Set[str] = {
    "company", "companies", "policy", "policies", "rule", "rules",
    "entity", "entities", "organization", "organizations",
    "organisation", "organisations", "document", "documents",
    "section", "sections", "clause", "clauses", "thing", "things",
    "item", "items", "data", "information", "report", "reports",
    "fund", "funds", "scheme", "schemes", "act", "acts",
}

_YEAR_RE = re.compile(r"\b(?:1[5-9]\d{2}|20\d{2}|21\d{2})\b")
_PUNCT_RE = re.compile(r"[^\w\s]")
_WS_RE = re.compile(r"\s+")


# --------------------------------------------------------------------------- #
# Small text helpers
# --------------------------------------------------------------------------- #
def _normalize_name(name: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    s = (name or "").lower().strip()
    s = _PUNCT_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip()
    return s


def _token_set(normalized: str) -> Set[str]:
    """Significant tokens of a normalized name (stopwords removed)."""
    return {t for t in normalized.split() if t and t not in _STOPWORDS}


def _acronym(name: str) -> str:
    """
    Generic acronym from initial letters of significant tokens.

        "Corporate Social Responsibility" -> "CSR"
        "Prime Minister CARES Fund"        -> "PMCF"

    Returns "" for single-token names (no acronym defined).
    """
    toks = [t for t in _normalize_name(name).split() if t not in _STOPWORDS]
    if len(toks) < 2:
        return ""
    return "".join(t[0] for t in toks).upper()


def _self_acronym(normalized: str) -> str:
    """
    Treat a single alphabetic token as a potential acronym string,
    e.g. "csr" -> "CSR". Lets us match an acronym entity against the
    multi-word entity it abbreviates.
    """
    toks = normalized.split()
    if len(toks) == 1 and toks[0].isalpha() and 2 <= len(toks[0]) <= 8:
        return toks[0].upper()
    return ""


def _years(name: str) -> Set[str]:
    """Years (1500-2199) present in a name."""
    return set(_YEAR_RE.findall(name or ""))


# --------------------------------------------------------------------------- #
# Union-Find (no NetworkX)
# --------------------------------------------------------------------------- #
class _UnionFind:
    __slots__ = ("parent", "rank")

    def __init__(self, n: int) -> None:
        self.parent: List[int] = list(range(n))
        self.rank: List[int] = [0] * n

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        # path compression
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


# --------------------------------------------------------------------------- #
# Embedding backend (graceful fallback)
# --------------------------------------------------------------------------- #
class _Embedder:
    """
    Wraps an embedding model. ``available`` is False when no model could be
    loaded, in which case callers redistribute the embedding weight.
    """

    def __init__(self, model: Optional[Any]) -> None:
        self.model = model
        self.available = model is not None
        self._cache: Dict[str, List[float]] = {}

        if self.model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)
                self.available = True
            except Exception as exc:  # noqa: BLE001 - any failure -> fallback
                print(
                    f"[entity_resolution] embeddings unavailable "
                    f"({type(exc).__name__}: {exc}); "
                    f"falling back to fuzz-weighted scoring."
                )
                self.available = False

    def encode(self, names: Sequence[str]) -> None:
        """Encode and L2-normalize all names into the cache."""
        if not self.available:
            return
        todo = [n for n in dict.fromkeys(names) if n not in self._cache]
        if not todo:
            return
        vectors = self.model.encode(
            todo, show_progress_bar=False, convert_to_numpy=False
        )
        for name, vec in zip(todo, vectors):
            values = [float(v) for v in (vec.tolist() if hasattr(vec, "tolist") else vec)]
            norm = sum(v * v for v in values) ** 0.5 or 1.0
            self._cache[name] = [v / norm for v in values]

    def similarity(self, a: str, b: str) -> float:
        """Cosine similarity of two cached, normalized vectors, clamped >= 0."""
        if not self.available:
            return 0.0
        va, vb = self._cache.get(a), self._cache.get(b)
        if va is None or vb is None:
            return 0.0
        dot = sum(x * y for x, y in zip(va, vb))
        return max(0.0, min(1.0, dot))


# --------------------------------------------------------------------------- #
# Internal node model
# --------------------------------------------------------------------------- #
class _Node:
    """A working entity node (post exact-merge), with aggregated provenance."""

    __slots__ = (
        "name", "type", "norm", "tokens", "acronym", "self_acronym",
        "years", "aliases", "chunk_ids", "page_nos", "source_documents",
        "_type_votes",
    )

    def __init__(self, name: str, etype: str) -> None:
        self.name: str = name
        self.type: str = etype
        self.norm: str = _normalize_name(name)
        self.tokens: Set[str] = _token_set(self.norm)
        self.acronym: str = _acronym(name)
        self.self_acronym: str = _self_acronym(self.norm)
        self.years: Set[str] = _years(name)
        self.aliases: Set[str] = set()
        self.chunk_ids: Set[str] = set()
        self.page_nos: Set[int] = set()
        self.source_documents: Set[str] = set()
        self._type_votes: Counter = Counter()

    def absorb(self, entity: Dict[str, Any]) -> None:
        """Fold a raw input entity's provenance into this node."""
        name = entity.get("name", "")
        if name and name != self.name:
            self.aliases.add(name)
        self.aliases.update(entity.get("aliases", []) or [])
        self.chunk_ids.update(entity.get("chunk_ids", []) or [])
        self.page_nos.update(entity.get("page_nos", []) or [])
        src = entity.get("source_document")
        if src:
            self.source_documents.add(src)
        self.source_documents.update(entity.get("source_documents", []) or [])
        etype = entity.get("type")
        if etype:
            self._type_votes[etype] += 1

    def finalize_type(self) -> None:
        """Pick the majority type among absorbed entities (deterministic)."""
        if self._type_votes:
            self.type = sorted(
                self._type_votes.items(), key=lambda kv: (-kv[1], kv[0])
            )[0][0]

    def canonical_score(self) -> int:
        """Higher = better canonical choice: len(chunk_ids)*10 + len(name)."""
        return len(self.chunk_ids) * 10 + len(self.name)


# --------------------------------------------------------------------------- #
# Pipeline stages
# --------------------------------------------------------------------------- #
def _load_graph(graph: Optional[Dict], graph_path: str) -> Dict[str, Any]:
    if graph is not None:
        return graph
    with open(graph_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _build_and_merge_exact(entities: Iterable[Dict[str, Any]]) -> List[_Node]:
    """
    Normalize, drop generic entities, and exact-match merge by normalized
    name (aggressive: merges across differing types, majority type wins).
    """
    by_norm: Dict[str, _Node] = {}
    for ent in entities:
        name = ent.get("name", "")
        norm = _normalize_name(name)
        if not norm or norm in _GENERIC_ENTITIES:
            continue  # generic / empty -> removed
        node = by_norm.get(norm)
        if node is None:
            node = _Node(name=name, etype=ent.get("type", "") or "")
            by_norm[norm] = node
        node.absorb(ent)
    nodes = list(by_norm.values())
    for node in nodes:
        node.finalize_type()
    # Deterministic ordering for everything downstream.
    nodes.sort(key=lambda n: n.norm)
    return nodes


def _acronym_match(a: _Node, b: _Node) -> bool:
    """True if the two nodes share an acronym or one expands the other."""
    if a.acronym and a.acronym == b.acronym:
        return True
    if a.self_acronym and b.acronym and a.self_acronym == b.acronym:
        return True
    if b.self_acronym and a.acronym and b.self_acronym == a.acronym:
        return True
    return False


def _generate_candidates(nodes: List[_Node]) -> Set[Tuple[int, int]]:
    """
    Blocking: build candidate pairs from cheap inverted indexes instead of
    comparing all pairs. A pair is a candidate if ANY holds:
        1. RapidFuzz token_set_ratio >= FUZZ_CANDIDATE_THRESHOLD
        2. shared acronym (or acronym/expansion match)
        3. >= MIN_TOKEN_OVERLAP shared normalized tokens
    """
    token_index: Dict[str, List[int]] = defaultdict(list)
    acronym_index: Dict[str, List[int]] = defaultdict(list)

    for i, node in enumerate(nodes):
        for tok in node.tokens:
            token_index[tok].append(i)
        if node.acronym:
            acronym_index[node.acronym].append(i)
        if node.self_acronym:
            acronym_index[node.self_acronym].append(i)

    rough: Set[Tuple[int, int]] = set()

    # Co-occurrence on shared tokens -> potential token-overlap / fuzz matches.
    for ids in token_index.values():
        if len(ids) < 2:
            continue
        for x in range(len(ids)):
            for y in range(x + 1, len(ids)):
                a, b = ids[x], ids[y]
                rough.add((a, b) if a < b else (b, a))

    # Co-occurrence on shared acronym key -> acronym / expansion matches.
    for ids in acronym_index.values():
        if len(ids) < 2:
            continue
        for x in range(len(ids)):
            for y in range(x + 1, len(ids)):
                a, b = ids[x], ids[y]
                rough.add((a, b) if a < b else (b, a))

    # Confirm each rough pair against the three rules.
    candidates: Set[Tuple[int, int]] = set()
    for a, b in rough:
        na, nb = nodes[a], nodes[b]
        overlap = len(na.tokens & nb.tokens)
        if overlap >= MIN_TOKEN_OVERLAP:
            candidates.add((a, b))
            continue
        if _acronym_match(na, nb):
            candidates.add((a, b))
            continue
        if _fuzz.token_set_ratio(na.norm, nb.norm) >= FUZZ_CANDIDATE_THRESHOLD:
            candidates.add((a, b))
    return candidates


def _score_pair(
    a: _Node, b: _Node, embedder: _Embedder
) -> Tuple[float, bool]:
    """
    Return (weighted_score, force_merge).

    Year protection: if both names carry years and the year sets differ,
    the pair is blocked (score 0, no force merge) regardless of similarity.
    """
    if a.years and b.years and a.years != b.years:
        return 0.0, False  # e.g. "Companies Act 2019" vs "... 2020"

    acronym_score = 1.0 if _acronym_match(a, b) else 0.0
    fuzz_score = _fuzz.token_set_ratio(a.norm, b.norm) / 100.0

    if embedder.available:
        emb_score = embedder.similarity(a.name, b.name)
        score = (
            emb_score * WEIGHT_EMBEDDING
            + fuzz_score * WEIGHT_FUZZ
            + acronym_score * WEIGHT_ACRONYM
        )
    else:
        # Fold the embedding weight into fuzz so scoring stays in [0, 1].
        fuzz_w = WEIGHT_FUZZ + WEIGHT_EMBEDDING
        score = fuzz_score * fuzz_w + acronym_score * WEIGHT_ACRONYM

    # Aggressive: a clean acronym/expansion match is essentially certain.
    force_merge = acronym_score == 1.0
    return score, force_merge


def _cluster(
    nodes: List[_Node],
    candidates: Set[Tuple[int, int]],
    embedder: _Embedder,
) -> _UnionFind:
    uf = _UnionFind(len(nodes))
    # Deterministic processing order.
    for a, b in sorted(candidates):
        score, force = _score_pair(nodes[a], nodes[b], embedder)
        if force or score >= MATCH_THRESHOLD:
            uf.union(a, b)
    return uf


def _select_canonical_and_merge(
    nodes: List[_Node], uf: _UnionFind
) -> Tuple[List[Dict[str, Any]], Dict[str, str], Dict[str, str]]:
    """
    Pick a canonical node per cluster and merge provenance.

    Returns:
        resolved_entities
        name_to_canonical    (original entity name -> canonical name)
        norm_to_canonical    (normalized name      -> canonical name)
    """
    clusters: Dict[int, List[int]] = defaultdict(list)
    for i in range(len(nodes)):
        clusters[uf.find(i)].append(i)

    resolved: List[Dict[str, Any]] = []
    name_to_canonical: Dict[str, str] = {}
    norm_to_canonical: Dict[str, str] = {}

    for member_ids in clusters.values():
        members = [nodes[i] for i in member_ids]
        # Canonical: highest (len(chunk_ids)*10 + len(name)); deterministic
        # tie-break by name (ascending).
        canonical = sorted(
            members, key=lambda n: (-n.canonical_score(), n.name)
        )[0]

        aliases: Set[str] = set()
        chunk_ids: Set[str] = set()
        page_nos: Set[int] = set()
        source_documents: Set[str] = set()
        type_votes: Counter = Counter()

        for m in members:
            aliases.update(m.aliases)
            aliases.add(m.name)
            chunk_ids.update(m.chunk_ids)
            page_nos.update(m.page_nos)
            source_documents.update(m.source_documents)
            type_votes.update(m._type_votes)
            name_to_canonical[m.name] = canonical.name
            norm_to_canonical[m.norm] = canonical.name
        aliases.discard(canonical.name)

        # Cluster-wide majority type (deterministic tie-break by type name).
        if type_votes:
            canonical_type = sorted(
                type_votes.items(), key=lambda kv: (-kv[1], kv[0])
            )[0][0]
        else:
            canonical_type = canonical.type

        resolved.append(
            {
                "name": canonical.name,
                "type": canonical_type,
                "aliases": sorted(aliases),
                "chunk_ids": sorted(chunk_ids),
                "page_nos": sorted(page_nos),
                "source_documents": sorted(source_documents),
            }
        )

    resolved.sort(key=lambda e: e["name"])
    return resolved, name_to_canonical, norm_to_canonical


def _rewrite_relationships(
    relationships: Iterable[Dict[str, Any]],
    name_to_canonical: Dict[str, str],
    norm_to_canonical: Dict[str, str],
) -> List[Dict[str, Any]]:
    """
    Map every endpoint to its canonical name, drop edges touching generic
    entities, and deduplicate on (source, relationship, target) while
    merging provenance.
    """

    def resolve_endpoint(raw: str) -> Optional[str]:
        if raw in name_to_canonical:
            return name_to_canonical[raw]
        norm = _normalize_name(raw)
        if norm in _GENERIC_ENTITIES:
            return None  # endpoint is a generic entity -> drop edge
        if norm in norm_to_canonical:
            return norm_to_canonical[norm]
        return raw  # unknown endpoint kept as-is

    merged: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for rel in relationships:
        src = resolve_endpoint(rel.get("source", ""))
        tgt = resolve_endpoint(rel.get("target", ""))
        relation = rel.get("relationship", "")
        if src is None or tgt is None or not src or not tgt:
            continue
        key = (src, relation, tgt)
        bucket = merged.get(key)
        if bucket is None:
            bucket = {
                "source": src,
                "relationship": relation,
                "target": tgt,
                "_chunk_ids": set(),
                "_page_nos": set(),
                "_source_documents": set(),
            }
            merged[key] = bucket
        bucket["_chunk_ids"].update(rel.get("chunk_ids", []) or [])
        bucket["_page_nos"].update(rel.get("page_nos", []) or [])
        src_doc = rel.get("source_document")
        if src_doc:
            bucket["_source_documents"].add(src_doc)
        bucket["_source_documents"].update(rel.get("source_documents", []) or [])

    resolved: List[Dict[str, Any]] = []
    for key in sorted(merged.keys()):
        b = merged[key]
        resolved.append(
            {
                "source": b["source"],
                "relationship": b["relationship"],
                "target": b["target"],
                "chunk_ids": sorted(b["_chunk_ids"]),
                "page_nos": sorted(b["_page_nos"]),
                "source_documents": sorted(b["_source_documents"]),
            }
        )
    return resolved


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def resolve_entities(
    graph: Optional[Dict[str, Any]] = None,
    graph_path: str = "data/raw_graph.json",
    model: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Resolve and deduplicate entities (and rewrite relationships) in a
    GraphRAG knowledge graph.

    Parameters
    ----------
    graph:
        In-memory graph dict. If None, loaded from ``graph_path``.
    graph_path:
        Path to a JSON graph file (used only when ``graph`` is None).
    model:
        Optional preloaded sentence-transformers model (anything with an
        ``.encode(list[str]) -> vectors`` method). If None, the module tries
        to load ``BAAI/bge-small-en-v1.5`` and falls back to fuzz-weighted
        scoring if that fails.

    Returns
    -------
    dict with keys ``entities`` and ``relationships``.
    """
    raw = _load_graph(graph, graph_path)
    raw_entities: List[Dict[str, Any]] = raw.get("entities", []) or []
    raw_relationships: List[Dict[str, Any]] = raw.get("relationships", []) or []

    original_entity_count = len(raw_entities)
    original_rel_count = len(raw_relationships)

    # Normalize + remove generic + exact-match merge.
    nodes = _build_and_merge_exact(raw_entities)

    # Candidate generation (blocking).
    candidates = _generate_candidates(nodes)

    # Encode only the names we actually need (all surviving nodes).
    embedder = _Embedder(model)
    embedder.encode([n.name for n in nodes])

    # Similarity scoring + Union-Find clustering.
    uf = _cluster(nodes, candidates, embedder)

    # Canonical selection + provenance merge.
    resolved_entities, name_to_canonical, norm_to_canonical = (
        _select_canonical_and_merge(nodes, uf)
    )

    # Relationship rewriting + dedup.
    resolved_relationships = _rewrite_relationships(
        raw_relationships, name_to_canonical, norm_to_canonical
    )

    # Diagnostics.
    resolved_entity_count = len(resolved_entities)
    print(f"Original entities:       {original_entity_count}")
    print(f"Resolved entities:       {resolved_entity_count}")
    print(f"Entities merged:         {original_entity_count - resolved_entity_count}")
    print(f"Original relationships:  {original_rel_count}")
    print(f"Resolved relationships:  {len(resolved_relationships)}")

    return {
        "entities": resolved_entities,
        "relationships": resolved_relationships,
    }


if __name__ == "__main__":  # pragma: no cover
    import argparse

    parser = argparse.ArgumentParser(description="Resolve GraphRAG entities.")
    parser.add_argument("--graph-path", default="data/raw_graph.json")
    parser.add_argument("--out", default=None, help="Optional output JSON path.")
    args = parser.parse_args()

    result = resolve_entities(graph_path=args.graph_path)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2, ensure_ascii=False)
        print(f"Wrote resolved graph -> {args.out}")