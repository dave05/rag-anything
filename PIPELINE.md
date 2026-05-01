# RAG-Anything: 8-Step Pipeline

A technical walkthrough of how RAG-Anything processes documents and answers queries — from raw file to final response.

---

## Overview

```
Document
   │
   ▼
Step 1: Parse ──────────────────────────────► content_list [{type, content, page_idx}]
   │
   ▼
Step 2: Separate ───────────────────────────► text_content + multimodal_items
   │                                               │
   ▼                                               ▼
Step 3: Text KG ─────────────────────────── Step 4: Cross-Modal KG
   │                                               │
   └───────────────────┬───────────────────────────┘
                       │
                       ▼
                Step 5: Graph Fusion ────────► Unified G = (V, E)
                       │
                       ▼
                Step 6: Dense Indexing ──────► Index I = (G, T)
                       │
                  [Query time]
                       │
                       ▼
                Step 7: Hybrid Retrieval ────► C(q) = C_stru(q) ∪ C_seman(q)
                       │
                       ▼
                Step 8: Synthesis ───────────► Response = VLM(q, P(q), V*(q))
```

---

## Step 1 — Document Parsing

**Goal:** Convert any document into a structured list of typed atomic content units `c_j = (t_j, x_j)`.

**How:**
One parser is configured at a time via `RAGAnythingConfig.parser`. The parser runs and outputs a `content_list` — a list of dicts where every block is already tagged with a `type`.

**Parsers:**

| Parser | Strengths | Multimodal support |
|---|---|---|
| **MinerU** (default) | CV layout model, high-fidelity PDF parsing | Full — text, image, table, equation |
| **Docling** | Office docs, HTML | Full — maps block types to standard format |
| **PaddleOCR** | OCR only | Text only — no layout analysis |

> Only one parser runs per session. If Docling can't handle an image file, MinerU is used as a fallback for that file only.

**Output format:**
```json
[
  { "type": "text",     "text": "Introduction...",       "page_idx": 0 },
  { "type": "image",    "img_path": "/abs/fig1.png",     "image_caption": ["Fig 1"], "page_idx": 1 },
  { "type": "table",    "table_body": "| col | ... |",   "table_caption": ["Table 1"], "page_idx": 2 },
  { "type": "equation", "text": "E=mc^2",                "text_format": "latex", "page_idx": 3 }
]
```

> Parse results are **cached** by MD5 hash of file path + config. Re-processing the same file with the same settings skips parsing entirely.

---

## Step 2 — Content Separation

**Goal:** Split the content list into two streams — one for text, one for everything else.

**How:** `separate_content()` reads the `type` field on each block:
- `type == "text"` → joined into a single `text_content` string with `\n\n`
- anything else → collected into `multimodal_items` list

> The type tag was already set by the parser. `separate_content()` does zero detection itself — it's a pure split on a pre-labeled field.

The full `content_list` is also set as the **context source** on all modal processors, so each processor can access surrounding page content (configurable window size `δ`) when generating descriptions.

---

## Step 3 — Text-Based Knowledge Graph Construction

**Goal:** Build a knowledge graph and vector index from all text content.

**How:** RAGAnything calls `lightrag.ainsert(text_content)` and delegates entirely to LightRAG.

LightRAG internally:

1. **Chunks** the text into overlapping token windows
2. **Embeds** each chunk → stores in `chunks_vdb`
3. **Extracts entities and relations** — the configured LLM is prompted to identify named entities (name, type, description) and semantic relations (source, target, description, keywords) from each chunk. No traditional NER model — the LLM does this in one call.
4. **Embeds** entities → stores in `entities_vdb`
5. **Embeds** relations → stores in `relationships_vdb`
6. **Writes** entities as nodes + relations as edges → `chunk_entity_relation_graph`

**Storage written:**

| Storage | What's written |
|---|---|
| `chunks_vdb` | Embedded text chunks |
| `entities_vdb` | Embedded text entities |
| `relationships_vdb` | Embedded text relations |
| `chunk_entity_relation_graph` | Entity nodes + relation edges |

---

## Step 4 — Cross-Modal Knowledge Graph Construction

**Goal:** Build a knowledge graph and vector index from images, tables, equations, and other non-text content.

**How:** RAGAnything runs `_process_multimodal_content_batch_type_aware()` — 7 internal stages:

### Stage 1 — Route and Generate Descriptions
Each multimodal item is routed to the correct processor based on its `type`:

| Content type | Processor | Model used |
|---|---|---|
| `image` | `ImageModalProcessor` | VLM (`vision_model_func`, falls back to LLM) |
| `table` | `TableModalProcessor` | LLM |
| `equation` | `EquationModalProcessor` | LLM |
| other | `GenericModalProcessor` | LLM |

All items processed **concurrently** under a semaphore. Each processor calls `generate_description_only()` with surrounding context, producing:
- `d_chunk` — detailed description optimized for retrieval
- `e_entity` — entity summary (name, type, description) for graph anchor

### Stage 2 — Format Chunks
Each description is wrapped in a typed template:
- `image_chunk` — includes path, captions, footnotes, enhanced caption
- `table_chunk` — includes caption, table body, footnote, enhanced caption
- `equation_chunk` — includes LaTeX, format, enhanced caption
- `generic_chunk` — fallback for custom types

`chunk_id = MD5(formatted_content)`

### Stage 3 — Store Chunks (VDB)
```
text_chunks.upsert(chunks)    ← raw content, needed for extract_entities()
chunks_vdb.upsert(chunks)     ← embedded, for semantic retrieval
```

### Stage 3.5 — Store Anchor Entities (KG + VDB)
Each modal item becomes an **anchor node** `v_mm` in the graph:
```
chunk_entity_relation_graph.upsert_node(entity_name, node_data)   ← KG
entities_vdb.upsert(entity_data)                                   ← VDB
full_entities.upsert(doc_entity_list)                              ← doc tracking
```

### Stage 4 — Extract Sub-Entities from Descriptions
LightRAG's own `extract_entities()` runs on the formatted chunk descriptions:
- LLM extracts fine-grained entities `V_j` and relations `E_j` from each description
- Returns `chunk_results` (not yet written to storage)

### Stage 5 — Add belongs_to Edges
Every sub-entity in `V_j` gets a `belongs_to` edge pointing to its parent anchor node `v_mm`:
```
edge: entity → belongs_to → v_mm   (weight = 10.0)
```
This is what makes cross-modal graph navigation work — sub-entities extracted from a table description are explicitly linked back to that table's anchor node.

### Stage 6 — Merge into Unified Graph (KG + VDB)
`merge_nodes_and_edges(chunk_results)` writes everything:
```
chunk_entity_relation_graph   ← sub-entity nodes + belongs_to edges
entities_vdb                  ← sub-entity embeddings
relationships_vdb             ← relation embeddings
full_entities                 ← updated doc-level entity list
full_relations                ← relation tracking
```

### Stage 7 — Update Document Status
```
doc_status.chunks_list += multimodal_chunk_ids
doc_status.multimodal_processed = True
```

**Storage written:**

| Storage | What's written |
|---|---|
| `chunks_vdb` | Embedded modal description chunks |
| `entities_vdb` | Anchor nodes + sub-entity embeddings |
| `relationships_vdb` | Sub-entity relation embeddings |
| `chunk_entity_relation_graph` | Anchor nodes + sub-entities + belongs_to edges |

---

## Step 5 — Graph Fusion (Entity Alignment)

**Goal:** Merge the text-based KG (Step 3) and cross-modal KG (Step 4) into one unified graph `G = (V, E)`.

**How:** There is no explicit alignment pass. Both graphs write to the **same storage** (`chunk_entity_relation_graph`) and use the same node ID scheme:

```
entity_id = MD5(entity_name, prefix="ent-")
```

If a text entity and a modal sub-entity share the same name (e.g. both extract "Novo Nordisk"), they hash to the same ID and automatically merge into one node. Entity names are the matching key — no semantic embedding similarity used for alignment.

> The paper describes this as "entity alignment via entity names as primary matching keys."

---

## Step 6 — Dense Index Creation

**Goal:** Create the complete retrieval index `I = (G, T)` where `T` is the embedding table.

**How:** Already done incrementally during Steps 3 and 4. By the time both KG construction steps are complete, the embedding table `T` contains:

| Component | Where stored |
|---|---|
| All chunk embeddings | `chunks_vdb` |
| All entity embeddings | `entities_vdb` |
| All relation embeddings | `relationships_vdb` |
| Graph structure | `chunk_entity_relation_graph` |

Default storage backends (no config required):
- **Graph**: NetworkX (local file, open source BSD)
- **Vector**: NanoVectorDB (local file, open source MIT)
- **KV**: JSON files

Pluggable alternatives: Neo4j, Milvus, Qdrant, ChromaDB, Faiss, PostgreSQL, MongoDB, and more via `lightrag_kwargs`.

---

## Step 7 — Cross-Modal Hybrid Retrieval

**Goal:** Given a query, retrieve the most relevant knowledge from `I = (G, T)`.

**How:** LightRAG's `aquery()` executes two complementary retrieval mechanisms:

### Structural Knowledge Navigation → `C_stru(q)`
1. Query analyzed for entity mentions and keywords
2. Exact entity matching against `chunk_entity_relation_graph`
3. Neighborhood expansion — traverse edges (including `belongs_to`) for multi-hop reasoning
4. Returns entities, relations, and their associated chunks

Best at: explicit relationships, cross-modal links, multi-hop patterns.

### Semantic Similarity Matching → `C_seman(q)`
1. Query embedded using same encoder as indexing
2. Dense vector search across `chunks_vdb`, `entities_vdb`, `relationships_vdb`
3. Top-k results by cosine similarity returned

Best at: semantically related content with no direct graph connection.

### Candidate Pool Unification
```
C(q) = C_stru(q) ∪ C_seman(q)
```
Multi-signal fusion scoring ranks the unified pool by:
- Structural importance (graph topology)
- Semantic similarity score
- Modality preference (query keywords like "figure", "table", "equation")

**Query modes available:**
- `naive` — vector search only
- `local` — graph local neighborhood
- `global` — graph global structure
- `hybrid` — local + global
- `mix` — all of the above

---

## Step 8 — Response Synthesis

**Goal:** Generate a final answer grounded in retrieved multimodal evidence.

**How:**

### Build Textual Context `P(q)`
Concatenate retrieved entity summaries, relation descriptions, and chunk contents with modality delimiters.

### Recover Visual Content `V*(q)`
For retrieved multimodal chunks — dereference `img_path` fields to load actual image files, base64-encode them for VLM input.

### Generate Response
```
Response = VLM(q, P(q), V*(q))
```
The VLM conditions jointly on:
- The user query `q`
- Assembled textual context `P(q)`
- Recovered visual artifacts `V*(q)`

> Textual proxies (`d_chunk`) enable efficient retrieval. Actual images are only loaded at synthesis time — preserving visual semantics without storing images in the vector DB.

**Query methods:**
- `aquery()` — text retrieval, LLM generates response
- `aquery_with_multimodal()` — retrieval + image recovery + VLM response

---

## Storage Summary

| Storage | Written at | Read at |
|---|---|---|
| `chunks_vdb` | Steps 3, 4 | Step 7 (semantic search) |
| `entities_vdb` | Steps 3, 4 | Step 7 (semantic search) |
| `relationships_vdb` | Steps 3, 4 | Step 7 (semantic search) |
| `chunk_entity_relation_graph` | Steps 3, 4 | Step 7 (graph traversal) |
| `text_chunks` | Steps 3, 4 | Step 4 Stage 4 (extract_entities) |
| `parse_cache` | Step 1 | Step 1 (cache hit check) |
| `doc_status` | Steps 3, 4 | Step 4 (multimodal status check) |

---

## Key Design Decisions

| Decision | Why |
|---|---|
| Dual-graph then merge | Building one unified graph risks losing modality-specific structural signals |
| Entity name as alignment key | LLMs extract consistent names; same name = same node, no extra alignment model needed |
| belongs_to edges | Links sub-entities back to modal anchors, enabling cross-modal graph traversal |
| Textual proxies for retrieval, real images at synthesis | Efficient vector search + rich VLM reasoning without bloating the index |
| LLM as entity extractor | No separate NER model — the same LLM does chunking, entity extraction, and description generation |
