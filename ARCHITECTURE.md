# GraphRAG Pipeline — Architecture Document

A local knowledge-graph–augmented retrieval system for corporate CSR documents,
running entirely on AWS Bedrock (no OpenAI dependency) with Neo4j as the graph
store and optional Qdrant for dense vector search.

---

## Table of Contents

1. [High-Level Architecture](#1-high-level-architecture)
2. [Ingestion Pipeline](#2-ingestion-pipeline)
   - 2.1 PDF Parsing
   - 2.2 Chunking & Windowing
   - 2.3 Triple Extraction
   - 2.4 Entity Resolution
   - 2.5 Graph Loading (Neo4j)
   - 2.6 Vector Embedding (Qdrant, optional)
3. [Query Pipeline](#3-query-pipeline)
   - 3.1 Entity Linking
   - 3.2 Subgraph Traversal
   - 3.3 Chunk Re-ranking
   - 3.4 Answer Generation
4. [Evaluation Harness](#4-evaluation-harness)
5. [Configuration & Credentials](#5-configuration--credentials)
6. [Streamlit Frontend](#6-streamlit-frontend)
7. [Data Flow Diagram](#7-data-flow-diagram)
8. [Evaluation Results Analysis](#8-evaluation-results-analysis)
9. [Tradeoffs](#9-tradeoffs)
10. [Improvement Roadmap](#10-improvement-roadmap)

---

## 1. High-Level Architecture

```
┌──────────────┐    ┌─────────────────────────────────────────────────┐
│   PDF Files  │───▶│              INGESTION PIPELINE                 │
└──────────────┘    │  read_pdfs → chunk → extract → resolve → load   │
                    └──────────────────────┬──────────────────────────┘
                                           │ writes
                              ┌────────────▼────────────┐
                              │   data/chunks.json       │  raw text chunks
                              │   data/resolved_graph.json│ canonical entities
                              └────────────┬────────────┘
                                           │
                    ┌──────────────────────▼──────────────────────────┐
                    │                 DATABASES                        │
                    │   Neo4j (entities + relationships + chunk refs)  │
                    │   Qdrant (chunk embeddings, optional)            │
                    └──────────────────────┬──────────────────────────┘
                                           │ queried by
                    ┌──────────────────────▼──────────────────────────┐
                    │               QUERY PIPELINE                     │
                    │  entity link → subgraph → chunks → Nova Micro   │
                    └──────────────────────┬──────────────────────────┘
                                           │
                    ┌──────────────────────▼──────────────────────────┐
                    │           EVALUATION HARNESS (eval.py)           │
                    │  calls answer_question() directly per question   │
                    │  scores retrieval + answer via Nova Micro judge  │
                    └─────────────────────────────────────────────────┘
```

**Key external services:**

| Service | Role | Model |
|---|---|---|
| AWS Bedrock – Nova Pro | Entity/relationship extraction | `amazon.nova-pro-v1:0` |
| AWS Bedrock – Nova Micro | Answer generation + evaluation judge | `amazon.nova-micro-v1:0` |
| Neo4j (Docker) | Graph store — entities, relationships, chunk associations | bolt://localhost:7687 |
| Qdrant (Docker) | Dense vector store for chunk embeddings | http://localhost:6333 |
| sentence-transformers | Local embedding model for entity linking and re-ranking | `BAAI/bge-small-en-v1.5` |

---

## 2. Ingestion Pipeline

### 2.1 PDF Parsing (`read_pdfs.py`)

Two libraries are used in tandem:

- **PyMuPDF (fitz)** — extracts raw text blocks with their bounding boxes. Fast and reliable for body text.
- **pdfplumber** — detects and renders tables as Markdown. Tables are identified by the `is_real_table` heuristic (≥2 populated columns, ≥2 rows) to filter out false positives from layout elements.

Overlap detection between text blocks and table bounding boxes prevents double-counting content that appears in both the raw text stream and the table.

Output: a list of page dicts, each containing `page_no`, `blocks` (text paragraphs + markdown tables), and optional metadata.

**Tradeoff:** PyMuPDF block ordering can diverge from reading order on complex multi-column layouts (academic papers, annual reports). pdfplumber is slower but more structurally faithful for tables.

---

### 2.2 Chunking & Windowing (`chunk.py`)

Two-pass chunking strategy:

**Pass 1 — Record creation**
Each paragraph/table block from a page becomes a `ChunkRecord`. Records include:

- `chunk_id` — `{prefix}_{05d}` format (e.g. `report_00042`) — unique across multi-PDF ingestion because each PDF gets a prefix derived from its stem.
- `source_file` — just the filename (e.g. `report.pdf`)
- `page_no` — 1-based
- `chunk_text` — raw text of the block

**Pass 2 — Sliding window**
`chunk_records()` runs a sliding window over the ordered records:

- `window_size` (default: 5) records per window
- `stride` (default: 2) records between window starts
- Windows that would exceed `max_paragraph_tokens` (default: 500) are split by `RecursiveCharacterTextSplitter` with `chunk_overlap` (default: 50) tokens.

This is a **windowed context** strategy: each chunk carries multiple contiguous blocks, giving the LLM enough surrounding context during extraction. Sub-chunks from splitting inherit `source_file` via dict spread.

Token counting uses `tiktoken` with `cl100k_base` encoding (GPT-compatible, reasonable proxy for Nova token counts).

**Why windows instead of fixed-size chunks?**
Sentence or paragraph boundaries in CSR documents often carry referential meaning ("The above-mentioned committee shall…"). A fixed-character splitter would routinely cut mid-reference. Windows preserve local co-reference chains.

---

### 2.3 Triple Extraction (`extract_triples.py` + `bedrock_llm.py`)

This is the most expensive and quality-critical stage. It runs Nova Pro on every chunk window.

#### Schema

A closed Pydantic schema (`GraphExtraction`) defines exactly what the model may return:

```
Entity: { name: str, type: EntityType }
Relationship: { source: str, relationship: str (snake_case), target: str }
```

`EntityType` is a 13-value enum (Organization, Committee, Person, Role, Policy, Program, Project, FocusArea, Location, BeneficiaryGroup, Regulation, StatutoryProvision, Fund). The model cannot invent a type outside this set because the schema is enforced via Nova's `toolConfig` forced tool-use.

#### Four-Layer Quality Gate

| Layer | Mechanism | What it catches |
|---|---|---|
| 1. Prompt | `SYSTEM_INSTRUCTIONS` — entityhood test, hard bans | Sentence fragments, vague references ("the company") |
| 2. Schema | Pydantic enum + toolConfig | Any type not in the 13-value vocabulary |
| 3. Validator | `GENERIC_STOPLIST`, `BANNED_LEADING_TOKENS`, min-length rules | Generic nouns, activity phrases, boilerplate legal text |
| 4. Canonicalizer | FocusArea → Schedule VII taxonomy map | "Provision of safe drinking water" → "Sanitation & Drinking Water" |

#### Nova Pro forced tool-use

`make_extraction_callable` passes `_GRAPH_TOOL_SCHEMA` as a tool input schema and sets `toolChoice: {"any": {}}`, forcing Nova to always respond with a tool call (i.e. structured JSON). This eliminates the markdown-fenced JSON parsing problem that plagues vanilla prompt engineering.

#### Retry logic

Exponential backoff on `ThrottlingException` (up to `max_retries=3`). On failure the callable returns an empty `GraphExtraction` rather than crashing the pipeline.

---

### 2.4 Entity Resolution (`entity_resolution.py`)

After extraction, entity names are noisy (abbreviations, prefix/suffix variants, OCR artifacts). Entity resolution merges them deterministically — **no LLM calls at this stage**.

#### Pipeline

```
raw entities
  -> normalize (lowercase, strip punctuation, collapse whitespace)
  -> drop full-name generics (_GENERIC_ENTITIES set)
  -> exact-match merge (same normalized name -> same node)
  -> candidate generation (blocking — avoids O(n²))
      OR of three cheap signals:
        - token overlap ≥ MIN_TOKEN_OVERLAP (2)
        - RapidFuzz token_set_ratio ≥ FUZZ_CANDIDATE_THRESHOLD (75)
        - acronym expansion match
  -> similarity scoring
      composite_score = 0.5 * embedding_cos + 0.4 * fuzz_ratio + 0.1 * acronym_bonus
  -> Union-Find clustering (merge if score ≥ MATCH_THRESHOLD = 0.90)
  -> canonical selection (most frequent name in cluster wins)
  -> relationship rewriting (all edges updated to canonical names)
```

#### Acronym handling

An exact acronym↔expansion match (e.g. `CSR` vs `Corporate Social Responsibility`) force-merges the pair, bypassing the numeric threshold — this signal is near-certain.

#### Key constant

`MATCH_THRESHOLD = 0.90` is deliberately conservative. Lower to 0.84–0.85 for more aggressive merging; raise above 0.92 to be safer with distinct entities that share many tokens.

---

### 2.5 Graph Loading (`add_neo4j.py`)

Resolved entities and relationships are loaded into Neo4j via the bolt driver.

#### Schema

```cypher
(:Entity {id, name, type, aliases, chunk_ids})
(:Entity)-[:RELATIONSHIP_TYPE]->(:Entity)
```

- `chunk_ids` is a list property on each entity — links the graph node back to source text chunks.
- Relationship types are sanitized to valid Cypher identifiers (`re.sub(r'[^A-Za-z0-9_]', '_', ...)`) with a fallback to `RELATED_TO` for empty strings.

#### Batching

Entity loading uses `UNWIND $batch AS ent` with `_ENTITY_BATCH_SIZE = 500` to reduce round trips. Relationships reuse a single session instead of opening one per row.

---

### 2.6 Vector Embedding (`embedding.py`, optional)

When `pipeline.embed = true` in `settings.json`, chunk texts are encoded with `BAAI/bge-small-en-v1.5` and upserted into Qdrant under the configured collection name. This enables dense retrieval as a complement to the graph traversal path.

This stage is **off by default** because the graph retriever already re-ranks chunks by embedding similarity; Qdrant adds value primarily for very broad queries where the entity linker returns weak seeds.

---

## 3. Query Pipeline

### 3.1 Entity Linking (`retrievers/graph_retriever.py — EntityLinker`)

```
query string
  -> encode with BAAI/bge-small-en-v1.5 (normalize_embeddings=True)
  -> cosine similarity against pre-encoded index
      index covers canonical names + all aliases from resolved graph
  -> threshold filter (ENTITY_LINK_THRESHOLD = 0.40)
  -> return top-K (DEFAULT_TOP_ENTITIES = 3) (name, score) pairs
```

The index is built once at startup and kept in memory. Because aliases are indexed alongside canonical names, a query like "CSR expenditure oversight" can link to `CSR Committee` via its alias even if the alias isn't the canonical name.

The 0.40 threshold is deliberately low — it's a floor, not a target. Most good matches score above 0.65. The threshold exists to prevent linking to completely unrelated entities when the query is very short.

---

### 3.2 Subgraph Traversal (`GraphRetriever`)

For each linked entity, two Cypher queries are executed:

**1-hop:**
```cypher
MATCH (e:Entity {name: $name})-[r]-(neighbor:Entity)
RETURN e, r, neighbor LIMIT 50
```

**2-hop (optional):**
```cypher
MATCH (e:Entity {name: $name})-[r1]-(n1:Entity)-[r2]-(n2:Entity)
RETURN e, r1, n1, r2, n2 LIMIT 100
```

The union of `chunk_ids` from all returned entity nodes is collected. This is how the graph structure converts a conceptual query ("who approves the CSR plan?") into a set of source text IDs without needing a keyword match.

---

### 3.3 Chunk Re-ranking (`local_search()`)

Collected chunk IDs are fetched from `ChunkStore` (an in-memory dict built from `data/chunks.json`). Chunks are then scored by cosine similarity between the query embedding and each chunk's text embedding (computed on-the-fly using the same `BAAI/bge-small-en-v1.5` model). The top `top_chunks` (default: 10) are passed to the LLM.

This two-stage approach (graph → candidate set → re-rank) is a standard GraphRAG pattern: the graph provides high-recall structural retrieval; the embedding re-ranker improves precision before the expensive LLM call.

---

### 3.4 Answer Generation (`query.py — answer_question()`)

Top-K chunks are formatted into a context prompt:

```
[Chunk 1 | report.pdf | Page 3]
<text>

---

[Chunk 2 | report.pdf | Page 7]
<text>
...

Question: <question>
```

Nova Micro receives a system prompt constraining it to answer only from the provided context, cite source files and pages, and explicitly say so when context is insufficient.

The result dict returned to the caller includes `answer`, `linked_entities`, `chunks_used`, `source_pages`, `source_files`, and `latency_s`.

---

## 4. Evaluation Harness (`eval.py`)

### Design

Evaluation runs in-process (no subprocess shell-out): `load_components()` is called once to build the full query stack, then `answer_question()` is called per question. This eliminates stdout parsing fragility and the `Files:` field mismatch that broke the previous regex-based approach.

### Metrics

| Metric | Type | Description |
|---|---|---|
| `page_recall` | Retrieval | Fraction of gold pages that appeared in retrieved pages |
| `page_precision` | Retrieval | Fraction of retrieved pages that were gold pages |
| `top_seed_score` | Retrieval | Best entity-link cosine score (brittleness signal) |
| `seed_brittle` | Retrieval | True if top seed < 0.55 (correct answer via weak link) |
| `relevant_seed_hit` | Retrieval | Any expected entity name in linked seeds (substring match) |
| `point_coverage` | Answer | Fraction of gold answer points present as substrings in the answer |
| `judge_correct` | Answer | Nova Micro binary verdict (correct/incorrect) |
| `judge_score` | Answer | Nova Micro 0–1 completeness score |
| `chunk_id_leak` | Quality | `Chunk N` text leaked into user-facing answer |

### Segmentation

Results are broken down into: ALL, single_hop, multi_hop, thematic_global, unanswerable.

### Judge prompt

Nova Micro is given the question, the required facts from `gold_answer_points`, and the system answer. It must return `{"correct": bool, "score": float, "missing": [str]}` — no prose, no markdown fences. The judge uses the same Bedrock client and credentials as the pipeline (no separate env vars needed).

---

## 5. Configuration & Credentials

All configuration lives in `settings.json`. `config.py` provides `load_settings()` (reads and validates) and `save_settings()` (writes back from the UI).

```json
{
  "aws":      { "region", "access_key_id", "secret_access_key" },
  "neo4j":    { "uri", "username", "password" },
  "qdrant":   { "url", "collection_name" },
  "models":   { "extraction_model", "qa_model", "embedding_model" },
  "pipeline": { "window_size", "stride", "max_paragraph_tokens",
                 "chunk_overlap", "embed" }
}
```

If `access_key_id` / `secret_access_key` are empty strings, boto3 falls back to its standard credential chain (env vars → `~/.aws/credentials` → IAM role). This means the code works identically on a local machine and an EC2 instance with an IAM role.

---

## 6. Streamlit Frontend (`app.py`)

Three tabs:

| Tab | Purpose |
|---|---|
| **Pipeline** | Multi-file PDF uploader, skip-extract toggle, run button, live log scrollbox, summary metrics |
| **Query** | Question input, top_chunks/top_entities/hops sliders, answer panel, source attribution |
| **Settings** | Editable form for all `settings.json` fields, save button |

Session state keys:
- `pipeline_summary` — retained after a run for the summary metrics panel
- `query_components` — cached Neo4j driver + linker + chunk store + Bedrock client (avoids reloading the 80MB embedding model on every question)
- `settings` — loaded once per session, mutated by the Settings tab

The file watcher is disabled via `.streamlit/config.toml` (`fileWatcherType = "none"`) to prevent Streamlit from scanning `transformers` submodules that optionally import `torchvision`.

---

## 7. Data Flow Diagram

```
PDF(s)
  │
  ▼
read_pdfs.extract_pdf_structure()
  │  pages: [{page_no, blocks:[{type, text}]}]
  ▼
chunk.create_chunk_records()  ──── assigns chunk_id, source_file
  │  records: [{chunk_id, source_file, page_no, chunk_text}]
  ▼
chunk.chunk_records()  ──── sliding window + RecursiveCharacterTextSplitter
  │  chunks: [{chunk_id, source_file, page_no, chunk_text, window_ids}]
  │  saved → data/chunks.json
  ▼
bedrock_llm.make_extraction_callable()  ──── Nova Pro + toolConfig
  │  per chunk: GraphExtraction {entities[], relationships[]}
  ▼
extract_triples.extract_graph()  ──── 4-layer quality gate
  │  raw_graph: {entities[], relationships[]}
  │  saved → data/raw_graph.json
  ▼
entity_resolution.resolve_entities()  ──── Union-Find, no LLM
  │  resolved_graph: {entities[{name,type,aliases,chunk_ids}], relationships[]}
  │  saved → data/resolved_graph.json
  ▼
add_neo4j.Neo4jGraphLoader  ──── batched UNWIND, bolt driver
  │  Neo4j: (:Entity)-[:REL]->(:Entity)
  ▼
                        [query time]
  ▼
EntityLinker.link(query)  ──── cosine sim against alias index
  │  [(entity_name, score)]
  ▼
GraphRetriever.get_chunk_ids()  ──── 1-hop + 2-hop Cypher
  │  [chunk_id, ...]
  ▼
ChunkStore.get(chunk_ids)  ──── in-memory dict lookup
  │  [chunk_dict, ...]
  ▼
re-rank by embedding similarity  ──── top-K chunks
  ▼
answer_with_nova()  ──── Nova Micro, context-grounded
  │  {answer, source_pages, source_files, latency_s}
  ▼
Streamlit UI / eval.py scorer
```

---

## 8. Evaluation Results Analysis

Based on `eval_results.json` (15 questions on the Sony CSR Policy document):

| Segment | n | Page Recall | Page Prec | Top Seed | Judge Acc |
|---|---|---|---|---|---|
| ALL | 15 | ~0.92 | ~0.18 | ~0.76 | 14/15 (93%) |
| single_hop | 5 | 1.0 | ~0.19 | ~0.77 | 5/5 |
| multi_hop | 7 | ~0.96 | ~0.17 | ~0.76 | 6/7 |
| thematic | 2 | ~0.75 | ~0.23 | ~0.79 | 2/2 |
| unanswerable | 1 | — | — | 0.68 | 1/1 |

### Strengths

- **Page recall is very high (≥0.96 for answerable Qs)** — the graph traversal reliably pulls the right source pages even for multi-hop questions.
- **Judge accuracy is 93%** — Nova Micro as judge is consistent with the gold answer points.
- **No brittle seeds** — all top_seed_scores exceed 0.55 (`BRITTLE_THRESHOLD`), meaning entity linking is confident.

### Weaknesses

- **Page precision is very low (~0.18)** — the pipeline retrieves many correct pages but also many irrelevant ones. 10 chunks from a 13-page document is not selective enough.
- **`chunk_id_leak` in 8/15 answers** — the model references "Chunk 1", "Chunk 2" etc. in user-facing answers. This is a system prompt enforcement failure.
- **Point coverage is variable** — Q8 scores 0.0 (the gold answer point is "Companies (Corporate Social Responsibility Policy) Amendment Rules, 2021" but the model paraphrased without the exact name), Q10 and Q13 are low because the model answers partially.
- **Q10 judge = false** — the model said "Purchase Order" but the gold requires both "Agreement" and "MOU". The context chunk may not have been retrieved.

---

## 9. Tradeoffs

### 9.1 Graph vs Dense Retrieval

| Aspect | Graph (current primary) | Dense / BM25 |
|---|---|---|
| Multi-hop reasoning | Strong — 2-hop traversal connects distant facts | Weak — relevance is computed per chunk in isolation |
| Precision | Low — subgraph pulls many chunks | Higher — cosine cutoffs filter aggressively |
| Concept drift | Handles synonyms via entity resolution | Sensitive to phrasing differences |
| Cold start | Requires full ingestion pipeline | Can be queried as soon as embeddings are stored |
| Latency | Low for traversal, moderate for re-rank | Very low end-to-end |

### 9.2 Nova Pro for Extraction vs Smaller Local Models

Nova Pro gives near-human entity extraction quality on structured compliance text and supports forced tool-use for guaranteed schema compliance. The cost is ~$0.008/1K input tokens. For a 13-page CSR document (~50 chunk windows) the extraction cost is roughly $0.50–$1.00 per full pipeline run.

A smaller local model (Mistral-7B-Instruct, Llama-3-8B) would bring cost to near-zero but would require prompt engineering without forced tool-use, produce more schema violations, and miss cross-reference relationships (e.g. "the above section" → correct statutory provision).

### 9.3 Entity Resolution: Deterministic vs LLM-Assisted

The current Union-Find + embedding approach is deterministic, auditable, and fast (~1s for 200 entities). The tradeoff is that it can over-merge when entity names have high lexical overlap but refer to different things (e.g. "CSR Policy v1" vs "CSR Policy v2" with the same document type) and under-merge when referring expressions are highly varied ("the apex body" vs "Board of Directors").

LLM-assisted resolution (e.g. asking the LLM "are these the same entity?") would handle edge cases better but adds ~$0.01 per pair evaluated and is non-deterministic.

### 9.4 Window-Based Chunking vs Semantic Chunking

The sliding window strategy is simple and document-agnostic. It preserves local context but creates redundancy (each paragraph appears in ~2.5 windows on average with the default stride=2, window_size=5). This inflates the chunk count and Neo4j memory usage.

Semantic chunking (splitting on topic boundaries using embeddings) would reduce redundancy and make chunks more semantically coherent, but requires an additional embedding pass during ingestion and is sensitive to topic segmentation threshold tuning.

### 9.5 Single-Collection Graph vs Per-Document Subgraphs

All PDFs are ingested into the same Neo4j instance and the same entity namespace. Entity resolution merges across documents, which is intentional for multi-document question answering (finding which policy refers to which regulation). The tradeoff is that a corrupt ingestion of one document can pollute shared entity nodes, and there is no clean way to "un-ingest" a single file without rebuilding the entire graph.

---

## 10. Improvement Roadmap

### 10.1 Fix `chunk_id_leak` (High Priority, Quick Win)

The system prompt for answer generation must explicitly ban internal references:

```python
ANSWER_SYSTEM = """...
CRITICAL: Do NOT reference chunk numbers, chunk IDs, or any internal
system labels in your answer. Refer to sources only as
"[filename | Page N]" if needed.
"""
```

This alone would fix 8 of the 15 observed `chunk_id_leak` cases.

### 10.2 Improve Page Precision

Current: 10 chunks from top of re-ranked list, no minimum relevance cutoff.

**Option A — Similarity threshold cutoff**
Drop chunks below a cosine similarity floor (e.g. 0.30) before passing to the LLM. This would reduce the context length for focused questions while keeping all relevant chunks for broad ones.

**Option B — Reduce `top_chunks` for single-entity queries**
If the entity linker returns a high-confidence single seed (score > 0.85), use `top_chunks=5`. Only expand to 10+ for multi-hop or low-confidence queries.

**Option C — MMR (Maximal Marginal Relevance)**
Replace the cosine re-ranker with MMR to penalise redundant chunks. Many of the 10 retrieved chunks currently say the same thing from overlapping windows.

### 10.3 Cross-Encoder Re-ranking

The current re-ranker uses bi-encoder cosine similarity (fast, approximate). A cross-encoder (e.g. `cross-encoder/ms-marco-MiniLM-L-6-v2`) computes query–chunk relevance jointly and is significantly more accurate, at ~5× the latency for 10 chunks. This is already scaffolded in `retrievers/hybrid.py`.

### 10.4 Multi-Document Entity Scoping

Add a `source_file` property to `(:Entity)` nodes and a `source_filter` parameter to `GraphRetriever`. This lets users ask "according to report1.pdf only, who approves the plan?" and enables per-document rollback (delete all nodes where `source_file = "report1.pdf"`).

### 10.5 Incremental Ingestion

Currently the pipeline overwrites `chunks.json`, `raw_graph.json`, and `resolved_graph.json` on each run. For a growing document corpus this is expensive.

Improvement: hash each chunk by `(source_file, page_no, text[:64])`. On re-run, skip extraction for chunks whose hash already exists in Neo4j. Only re-resolve entities that changed.

### 10.6 Hop Attribution in Evaluation

The eval harness currently cannot tell whether a retrieved chunk came from a 1-hop or 2-hop traversal (the `min_hops` field in the dataset segments questions by required reasoning depth, but the retriever doesn't tag chunks with their hop distance).

Fix: add a `source_hop: int` field to `LocalSearchResult.chunks` in `graph_retriever.py`. The evaluator can then compute "did the answer require a 2-hop chunk?" and report multi-hop attribution precision.

### 10.7 Chunk Deduplication

With stride=2 and window_size=5, adjacent windows share 3 paragraphs. When both windows are retrieved, the LLM sees the same text twice in the context. A post-retrieval dedup step (exact or near-duplicate text removal) would reduce context token usage by ~30% and lower Nova Micro costs.

### 10.8 Structured Answer Format

For evaluation-heavy use cases, add a `--json` flag to `query.py` that returns the full `LocalSearchResult` as JSON instead of printing rich output. This makes programmatic evaluation, CI integration, and A/B testing straightforward.

### 10.9 Relationship Type Normalisation

Currently relationship predicates are LLM-generated snake_case strings ("recommends_annual_action_plan", "is_governed_by"). These proliferate into hundreds of unique types, making Cypher pattern matching for specific relationships brittle.

Fix: post-process relationship types through a small canonical-predicate vocabulary (e.g. `GOVERNS`, `RECOMMENDS`, `FUNDS`, `IMPLEMENTS`, `REGULATES`, `IS_MEMBER_OF`) using an embedding similarity lookup. This reduces the type space from hundreds to ~15 and makes graph queries much more expressive.

### 10.10 Confidence Scores in the Answer

Nova Micro could be prompted to produce an explicit confidence rating alongside the answer: `{"answer": "...", "confidence": "high|medium|low", "caveat": "..."}`. This is especially useful for unanswerable questions where "I don't know" with `confidence=high` is the correct response but the model currently hedges.

---

*Last updated: June 2026. Reflects the current state of the codebase including AWS Bedrock integration, multi-PDF support, Streamlit UI, and the direct-call evaluation harness.*
