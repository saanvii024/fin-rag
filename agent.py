import os
from typing import TypedDict
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langfuse.langchain import CallbackHandler
from retriever import HybridRetriever

load_dotenv()

llm = ChatOpenAI(
    model=os.getenv("LLM_MODEL", "openai/gpt-oss-120b"),
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
    temperature=0,
)
retriever = HybridRetriever()


class AgentState(TypedDict):
    question: str
    sub_queries: list[str]
    chunks: list[dict]
    answer: str


def decompose_query(state: AgentState) -> dict:
    prompt = (
        "Break the financial question into 1 to 3 concise search queries for SEC filings. "
        "Return one query per line, no bullets or numbering.\n\n"
        f"Question: {state['question']}"
    )
    resp = llm.invoke(prompt).content.strip()
    queries = [q.strip("- •0123456789. ") for q in resp.splitlines() if q.strip()]
    return {"sub_queries": queries[:3] or [state["question"]]}


def retrieve_context(state: AgentState) -> dict:
    seen = {}
    for q in state["sub_queries"]:
        for hit in retriever.search(q, top_k=4, mode="rerank"):
            if hit["id"] not in seen or hit["score"] > seen[hit["id"]]["score"]:
                seen[hit["id"]] = hit
    ranked = sorted(seen.values(), key=lambda x: x["score"], reverse=True)[:5]
    return {"chunks": ranked}


def verify_and_answer(state: AgentState) -> dict:
    context = "\n\n".join(
        f"[{c['source']} p.{c['page']} | {c['type']}]\n{c['content']}"
        for c in state["chunks"]
    )
    prompt = (
        "You are a financial analyst and citation verifier. Answer the question using ONLY "
        "the provided filing excerpts. Cite exact page numbers like [aapl_10k.pdf p.28] "
        "after every figure or claim. If the context does not contain the answer, say so.\n\n"
        f"Context:\n{context}\n\nQuestion: {state['question']}"
    )
    answer = llm.invoke(prompt).content.strip()
    return {"answer": answer}


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("decompose", decompose_query)
    g.add_node("retrieve", retrieve_context)
    g.add_node("verify", verify_and_answer)

    g.set_entry_point("decompose")
    g.add_edge("decompose", "retrieve")
    g.add_edge("retrieve", "verify")
    g.add_edge("verify", END)
    return g.compile()


def get_config() -> dict:
    # attach langfuse callback when keys are configured
    if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        return {"callbacks": [CallbackHandler()]}
    return {}


graph = build_graph()

if __name__ == "__main__":
    out = graph.invoke(
        {"question": "What were Apple's total net sales and gross margin?"},
        config=get_config(),
    )
    print("Sub-queries:", out["sub_queries"])
    print("\nAnswer:\n", out["answer"])