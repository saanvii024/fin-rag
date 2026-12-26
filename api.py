import json
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from agent import graph, get_config, retriever
from retriever import COLLECTION

app = FastAPI(title="Financial Document Intelligence API")


class QueryRequest(BaseModel):
    question: str


@app.get("/health")
def health():
    try:
        qdrant_ready = retriever.client.collection_exists(COLLECTION)
    except Exception:
        qdrant_ready = False
    return {"status": "ok" if qdrant_ready else "degraded", "qdrant_ready": qdrant_ready}


@app.post("/query")
def query_stream(req: QueryRequest):
    def event_stream():
        for update in graph.stream({"question": req.question}, config=get_config(), stream_mode="updates"):
            node, data = next(iter(update.items()))
            payload = {"node": node, "data": data}
            yield f"data: {json.dumps(payload)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
