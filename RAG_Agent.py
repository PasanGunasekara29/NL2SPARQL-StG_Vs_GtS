
# ==========================================
# Unified RAG Agent File (single .py module)
# ==========================================

import json
import re
from typing import Any, Dict, List, Optional, Union
from typing import TypedDict, List, Annotated
import operator

from langchain.schema import HumanMessage, SystemMessage, BaseMessage
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import ToolNode
from langgraph.graph import StateGraph, END
from langchain.tools import tool

from sentence_transformers import SentenceTransformer
import chromadb


# ---------------------------------------------------------
# Utility functions
# ---------------------------------------------------------
def _clean_text(s: Optional[str]) -> str:
    if s is None:
        return ""
    return re.sub(r"\s+", " ", s).strip()


def _ensure_sparql_quote(s: str) -> str:
    s = s.strip()
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        s = s[1:-1].strip()
    return s


def format_retrieved_context_payload(
    payload: Union[str, Dict[str, Any]],
    min_similarity: float = 0.0
) -> str:

    if isinstance(payload, str):
        try:
            payload_obj = json.loads(payload)
        except:
            raise ValueError("Payload must be dict or JSON string")
    elif isinstance(payload, dict):
        payload_obj = payload
    else:
        raise ValueError("payload must be a dict or JSON string")

    items = payload_obj.get("retrieved_context", [])
    lines = []

    for it in items:
        english = _clean_text(it.get("english_text") or it.get("text") or "")
        sparql = it.get("sparql_query") or it.get("sparql") or it.get("SPARQL") or it.get("sparql_dbpedia18") or ""
        sparql = _clean_text(sparql)
        sparql = _ensure_sparql_quote(sparql)

        sim = it.get("similarity_score", 1.0)
        try:
            sim_val = float(sim)
        except:
            sim_val = 1.0

        if sim_val <= min_similarity:
            continue
        if not english and not sparql:
            continue

        sparql_quoted = f"'{sparql}'" if sparql else "''"
        line = f"{english} conversion to SPARQL is {sparql_quoted}"
        lines.append(line)

    return "\n".join(lines)


# ---------------------------------------------------------
# Agent State
# ---------------------------------------------------------
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]


# ---------------------------------------------------------
# RAG Retrieval Tool
# ---------------------------------------------------------
@tool
def rag_retrieve(question: str, top_k: int = 3):
    """Retrieve relevant QA context from Chroma vector store."""
    top_k =3

    model = SentenceTransformer("all-MiniLM-L6-v2")
    client = chromadb.PersistentClient(path="./LC_QuAD2.0")
    collection = client.get_collection(name="qa_collection")

    query_embedding = model.encode([question], normalize_embeddings=True).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=top_k)

    output = []
    for doc, meta, dist in zip(results["documents"][0],
                               results["metadatas"][0],
                               results["distances"][0]):

        sparql_query = None
        if isinstance(meta, dict):
            sparql_query = (
                meta.get("sparql") or
                meta.get("sparql_query") or
                meta.get("SPARQL") or
                meta.get("sparql_dbpedia18")
            )
        elif isinstance(meta, str):
            sparql_query = meta

        output.append({
            "english_text": doc,
            "sparql_query": sparql_query,
            "similarity_score": round(1 - dist, 4)
        })

    return {"retrieved_context": output}


# ---------------------------------------------------------
# Build RAG Agent (LLM passed as argument)
# ---------------------------------------------------------
def build_rag_agent(llm: ChatOpenAI):
    """
    Build the RAG agent graph, injecting LLM dynamically.
    """

    llm_with_tools = llm.bind_tools([rag_retrieve])
    tool_node = ToolNode([rag_retrieve])

    def call_model(state: AgentState):
        return {"messages": [llm_with_tools.invoke(state["messages"])]}

    def should_continue(state: AgentState):
        last = state["messages"][-1]

        if getattr(last, "tool_calls", None):
            return "tools"
        if last.type == "tool":
            return "end"
        return "end"

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", tool_node)
    workflow.set_entry_point("agent")

    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            "end": END,
        }
    )

    workflow.add_edge("tools", END)

    return workflow.compile()


# ---------------------------------------------------------
# Run RAG Agent
# ---------------------------------------------------------
def run_rag_agent(query: str, llm: ChatOpenAI):
    app = build_rag_agent(llm)

    system_prompt = """
You are a Retrieval Agent.

RULES:
1. You must ALWAYS call the tool `rag_retrieve`.
2. Call it exactly once per user query.
3. Use the user’s question as the `question` argument.
4. Use integer top_k (default = 3).
5. Do NOT answer the question.
6. Output ONLY the tool result.
7. No extra text.
"""

    state = {
        "messages": [
            SystemMessage(content=system_prompt),
            HumanMessage(content=query)
        ]
    }

    result = app.invoke(state)

    try:
        output = result["messages"][-1].content
        formatted = format_retrieved_context_payload(output, min_similarity=0.0)
        return formatted
    except:
        return run_rag_agent(query, llm)


# ---------------------------------------------------------
# Example usage (optional)
# ---------------------------------------------------------
if __name__ == "__main__":
    # Example LLM injection
    llm = ChatOpenAI(
        model_name="hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Llama-3.2-3B-Instruct-Q8_0.gguf",
        base_url="http://localhost:11434/v1",
        openai_api_key="YOUR_KEY"
    )

    print(run_rag_agent("Who won both the Nobel Prize and the Oscars?", llm))
