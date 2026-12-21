import operator
import os
from typing import Annotated, Any, Callable, Dict, List, Optional, TypedDict

import httpx
from langgraph.graph import END, StateGraph

MAX_TOOL_ROUNDS = int(os.environ.get("MAX_TOOL_ROUNDS", "3"))

RAG_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "cari_resep_rag",
        "description": (
            "Mencari resep masakan dari database 999 resep Cookpad dan dokumen "
            "kuliner (PDF/TXT/MD) yang ada di knowledge base Dobi AI. Gunakan "
            "untuk pertanyaan resep, bahan, bumbu, takaran, atau isi dokumen."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Pertanyaan resep, nama masakan, atau bahan yang dicari",
                }
            },
            "required": ["query"],
        },
    },
}


class AgentState(TypedDict):
    messages: Annotated[List[Dict[str, Any]], operator.add]
    tools_used: Annotated[List[str], operator.add]


def _count_tool_rounds(messages: List[Dict[str, Any]]) -> int:
    return sum(1 for m in messages if m.get("role") == "tool")


def _ollama_chat(
    base_url: str,
    model: str,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"num_ctx": 4096, "num_predict": 1000, "temperature": 0.4},
    }
    if tools:
        payload["tools"] = tools

    with httpx.Client(timeout=180.0) as client:
        resp = client.post(f"{base_url.rstrip('/')}/api/chat", json=payload)
        resp.raise_for_status()
        return resp.json().get("message", {"role": "assistant", "content": ""})


def build_dobi_agent(
    rag_search_fn: Callable[[str], str],
    ollama_base_url: str,
    model_name: str = "llama3.2:3b",
    trace: Any = None,
):
    """Membangun LangGraph StateGraph agent dengan tool 'cari_resep_rag' dan tracing Langfuse."""
    tools_schema = [RAG_TOOL_SCHEMA]

    def call_model(state: AgentState) -> Dict[str, Any]:
        generation = (
            trace.generation(name="agent_call_model", model=model_name, input=state["messages"])
            if trace
            else None
        )
        msg = _ollama_chat(ollama_base_url, model_name, state["messages"], tools=tools_schema)
        if generation:
            generation.end(output=msg)
        return {"messages": [msg]}

    def call_tool(state: AgentState) -> Dict[str, Any]:
        last_message = state["messages"][-1]
        tool_messages: List[Dict[str, Any]] = []
        used: List[str] = []

        for call in last_message.get("tool_calls", []):
            fn = call.get("function", {})
            name = fn.get("name", "")
            args = fn.get("arguments") or {}
            span = trace.span(name=f"agent_tool:{name}", input=args) if trace else None

            try:
                if name == "cari_resep_rag":
                    query = str(args.get("query", "")).strip()
                    result = rag_search_fn(query) if query else "Query pencarian kosong."
                    used.append(name)
                else:
                    result = f"Tool '{name}' tidak dikenal."
            except Exception as exc:
                result = f"Gagal menjalankan tool '{name}': {exc}"

            if span:
                span.end(output={"result_preview": result[:300]})
            tool_messages.append(
                {
                    "role": "tool",
                    "content": result,
                    "tool_call_id": call.get("id"),
                    "name": name,
                }
            )

        return {"messages": tool_messages, "tools_used": used}

    def force_answer(state: AgentState) -> Dict[str, Any]:
        msg = _ollama_chat(ollama_base_url, model_name, state["messages"], tools=None)
        return {"messages": [msg]}

    def should_continue(state: AgentState) -> str:
        last_message = state["messages"][-1]
        if last_message.get("tool_calls"):
            if _count_tool_rounds(state["messages"]) >= MAX_TOOL_ROUNDS:
                return "force_answer"
            return "call_tool"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("call_model", call_model)
    graph.add_node("call_tool", call_tool)
    graph.add_node("force_answer", force_answer)
    graph.set_entry_point("call_model")
    graph.add_conditional_edges(
        "call_model",
        should_continue,
        {"call_tool": "call_tool", "force_answer": "force_answer", END: END},
    )
    graph.add_edge("call_tool", "call_model")
    graph.add_edge("force_answer", END)

    return graph.compile()
