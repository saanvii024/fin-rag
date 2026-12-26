import os
import json
from pathlib import Path
from qdrant_client import QdrantClient, models
from fastembed import TextEmbedding, SparseTextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

COLLECTION = "fin_docs"
CHUNKS_PATH = Path("data/chunks.json")


class HybridRetriever:
    def __init__(self, url: str | None = None):
        self.client = QdrantClient(url=url or os.getenv("QDRANT_URL", "http://localhost:6333"))
        self.dense = TextEmbedding("BAAI/bge-small-en-v1.5")
        self.sparse = SparseTextEmbedding("Qdrant/bm25")
        self.reranker = TextCrossEncoder("Xenova/ms-marco-MiniLM-L-6-v2")

    def index(self, chunks_path: Path = CHUNKS_PATH):
        chunks = json.loads(chunks_path.read_text())
        texts = [c["content"] for c in chunks]

        dense_vecs = list(self.dense.embed(texts))
        sparse_vecs = list(self.sparse.embed(texts))

        if self.client.collection_exists(COLLECTION):
            self.client.delete_collection(COLLECTION)

        self.client.create_collection(
            collection_name=COLLECTION,
            vectors_config={
                "dense": models.VectorParams(size=len(dense_vecs[0]), distance=models.Distance.COSINE)
            },
            sparse_vectors_config={
                "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )

        points = [
            models.PointStruct(
                id=c["id"],
                vector={
                    "dense": dense_vecs[i].tolist(),
                    "bm25": models.SparseVector(
                        indices=sparse_vecs[i].indices.tolist(),
                        values=sparse_vecs[i].values.tolist(),
                    ),
                },
                payload=c,
            )
            for i, c in enumerate(chunks)
        ]
        self.client.upsert(collection_name=COLLECTION, points=points)
        print(f"indexed {len(points)} chunks into qdrant/{COLLECTION}")

    def search(self, query: str, top_k: int = 5, mode: str = "rerank") -> list[dict]:
        q_dense = next(self.dense.query_embed(query)).tolist()

        if mode == "naive":
            hits = self.client.query_points(
                collection_name=COLLECTION,
                query=q_dense,
                using="dense",
                limit=top_k,
            ).points
        else:
            q_sparse = next(self.sparse.query_embed(query))
            prefetch_limit = top_k * 4 if mode == "rerank" else top_k

            hits = self.client.query_points(
                collection_name=COLLECTION,
                prefetch=[
                    models.Prefetch(query=q_dense, using="dense", limit=prefetch_limit),
                    models.Prefetch(
                        query=models.SparseVector(
                            indices=q_sparse.indices.tolist(),
                            values=q_sparse.values.tolist(),
                        ),
                        using="bm25",
                        limit=prefetch_limit,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=prefetch_limit,
            ).points

        results = [{**h.payload, "score": round(h.score, 4)} for h in hits]

        if mode == "rerank" and results:
            scores = list(self.reranker.rerank(query, [r["content"] for r in results]))
            for r, s in zip(results, scores):
                r["score"] = round(float(s), 4)
            results.sort(key=lambda x: x["score"], reverse=True)
            results = results[:top_k]

        return results


if __name__ == "__main__":
    retriever = HybridRetriever()
    retriever.index()

    test_q = "What was Apple's net sales and gross margin?"
    for hit in retriever.search(test_q, top_k=3, mode="rerank"):
        print(f"\n[p.{hit['page']} | {hit['type']} | score={hit['score']}]")
        print(hit["content"][:220].replace("\n", " "))