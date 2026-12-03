# What I Learned: Frame Indexing (DRAFT)

I should rewrite this after studying and running the implementation.

**Inverted index and FTS5:** an inverted index maps words to matching frame IDs. SQLite FTS5
supports exact keyword search and ranking. It is strong for queries such as `truck` or `main gate`.

**Embeddings and cosine similarity:** an embedding maps text to a vector. Cosine similarity compares
direction, so similar captions can rank near each other even when the exact words differ.

**Flat search vs ANN:** a flat scan compares every vector and is simple but slower at scale. IVF and
HNSW trade setup or memory for faster approximate search. HNSW is a graph-based ANN approach.

**Hybrid search:** SQL filters give exact object and time constraints, FTS5 gives lexical recall,
and vector search gives semantic recall. Reciprocal rank fusion can combine ranked lists.

**Keyframes:** only meaningful scene changes or time gaps receive the more expensive keyframe path.
Every frame remains in the SQLite metadata index, so retrieval is complete but reasoning can be sparse.
