"""LangGraph Corrective RAG (CRAG) workflow backed by FastMCP hybrid search and Tavily fallback."""

from __future__ import annotations

import argparse
import asyncio
import json
from functools import lru_cache
from typing import TypedDict

from fastmcp import Client
from langchain_community.tools import TavilySearchResults
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

from hybrid_search_crag.config import (
    LLM_MODEL,
    MCP_SERVER_URL,
    RETRIEVAL_MODE,
    TAVILY_MAX_RESULTS,
)


class CRAGState(TypedDict):
    """State passed between nodes in the Corrective RAG graph."""

    query: str
    transformed_query: str
    documents: list[str]
    web_search_needed: bool
    confidence_score: str  # "CORRECT", "AMBIGUOUS", "INCORRECT"
    generation: str
    retry_count: int


class GradeDocument(BaseModel):
    """Binary relevance grade returned by the LLM document grader."""

    binary_score: str = Field(description="Relevance score: 'yes' or 'no'")


GRADE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a strict grader assessing retrieved document relevance to the user question. "
                "If the document contains keyword(s) or semantic context related to the question, "
                "grade it as 'yes', otherwise 'no'."
            ),
        ),
        ("human", "Retrieved Document:\n{document}\nUser question: {query}"),
    ]
)

REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a query rewriter. Formulate an optimized, search-engine friendly query for web search.",
        ),
        (
            "human",
            "Original query: {query}\nProvide only the rewritten search query text.",
        ),
    ]
)

GENERATE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are an assistant for question-answering tasks. "
                "Use the provided context to answer the question. "
                "If you do not know the answer, state that you don't know."
            ),
        ),
        ("human", "Question: {query}\nContext:\n{context}\nAnswer:"),
    ]
)


@lru_cache(maxsize=1)
def get_llm() -> ChatGoogleGenerativeAI:
    """Return a lazily initialized Gemini chat model."""
    return ChatGoogleGenerativeAI(model=LLM_MODEL)


@lru_cache(maxsize=1)
def get_structured_grader():
    """Return the LLM configured for structured document relevance grading."""
    return get_llm().with_structured_output(GradeDocument)


@lru_cache(maxsize=1)
def get_web_search_tool() -> TavilySearchResults:
    """Return a lazily initialized Tavily search tool."""
    return TavilySearchResults(k=TAVILY_MAX_RESULTS)


def extract_text(content: object) -> str:
    """Safely extract plain string text from an LLM response content payload."""
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        ).strip()
    return str(content).strip()


def get_mcp_client() -> Client:
    """Return a FastMCP client targeting the configured MCP server URL."""
    return Client(MCP_SERVER_URL)


async def retrieve_mcp_node(state: CRAGState) -> dict:
    """Query the FastMCP hybrid search server for candidate documents."""
    query = state["query"]
    payload: dict[str, object] = {"query": query, "top_k": 5}
    if RETRIEVAL_MODE != "hybrid_rerank":
        payload["mode"] = RETRIEVAL_MODE

    async with get_mcp_client() as client:
        search_results = await client.call_tool(
            "search_knowledge_base",
            payload,
        )
    items = json.loads(search_results.content[0].text)
    docs = [item["text"] for item in items]
    return {
        "documents": docs,
        "retry_count": state.get("retry_count", 0),
    }


async def grade_single_doc(doc: str, query: str) -> str:
    """Grade a single document's relevance to the user query."""
    messages = await GRADE_PROMPT.ainvoke({"document": doc, "query": query})
    response = await get_structured_grader().ainvoke(messages)
    return response.binary_score.strip().lower()


async def grade_documents_node(state: CRAGState) -> dict:
    """Grade retrieved documents concurrently and determine confidence score."""
    query = state["query"]
    documents = state["documents"]

    if not documents:
        return {
            "documents": [],
            "confidence_score": "INCORRECT",
            "web_search_needed": True,
        }

    results = await asyncio.gather(
        *(grade_single_doc(doc, query) for doc in documents)
    )
    relevant_docs = [
        doc for doc, grade in zip(documents, results) if grade == "yes"
    ]

    total_docs = len(documents)
    relevant_count = len(relevant_docs)

    if relevant_count > total_docs / 2:
        confidence = "CORRECT"
        web_search = False
    elif relevant_count > 0:
        confidence = "AMBIGUOUS"
        web_search = True
    else:
        confidence = "INCORRECT"
        web_search = True

    return {
        "documents": relevant_docs,
        "confidence_score": confidence,
        "web_search_needed": web_search,
    }


async def transform_query_node(state: CRAGState) -> dict:
    """Rewrite the user query to improve external web search retrieval quality."""
    messages = await REWRITE_PROMPT.ainvoke({"query": state["query"]})
    response = await get_llm().ainvoke(messages)
    return {"transformed_query": extract_text(response.content)}


async def web_search_node(state: CRAGState) -> dict:
    """Execute Tavily web search fallback and merge or replace context."""
    search_query = state.get("transformed_query") or state["query"]
    search_results = await get_web_search_tool().ainvoke({"query": search_query})
    web_docs = [res["content"] for res in search_results]

    if state["confidence_score"] == "INCORRECT":
        combined_docs = web_docs
    else:
        combined_docs = state["documents"] + web_docs

    return {"documents": combined_docs}


async def generate_node(state: CRAGState) -> dict:
    """Synthesize the final answer from validated context."""
    context = "\n\n".join(state["documents"])
    messages = await GENERATE_PROMPT.ainvoke(
        {"query": state["query"], "context": context}
    )
    response = await get_llm().ainvoke(messages)
    return {"generation": extract_text(response.content)}


def route_after_grading(state: CRAGState) -> str:
    """Route to generation when retrieval is CORRECT, otherwise rewrite for web search."""
    if state["confidence_score"] == "CORRECT":
        return "generate"
    return "transform_query"


def build_crag_graph():
    """Construct and compile the Corrective RAG StateGraph."""
    builder = StateGraph(CRAGState)

    builder.add_node("retrieve_mcp", retrieve_mcp_node)
    builder.add_node("grade_documents", grade_documents_node)
    builder.add_node("transform_query", transform_query_node)
    builder.add_node("web_search", web_search_node)
    builder.add_node("generate", generate_node)

    builder.set_entry_point("retrieve_mcp")
    builder.add_edge("retrieve_mcp", "grade_documents")
    builder.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "generate": "generate",
            "transform_query": "transform_query",
        },
    )
    builder.add_edge("transform_query", "web_search")
    builder.add_edge("web_search", "generate")
    builder.add_edge("generate", END)

    return builder.compile()


crag_app = build_crag_graph()


async def run_crag_traced(query: str, app=None) -> dict[str, object]:
    """Execute the CRAG graph and capture full node trajectory, tools, and contexts."""
    target_app = app or crag_app
    initial_state: CRAGState = {
        "query": query,
        "transformed_query": "",
        "documents": [],
        "web_search_needed": False,
        "confidence_score": "",
        "generation": "",
        "retry_count": 0,
    }

    retrieved_contexts: list[str] = []
    graded_contexts: list[str] = []
    final_contexts: list[str] = []
    tools_called: list[dict[str, object]] = []
    node_sequence: list[str] = []
    final_state: dict[str, object] = dict(initial_state)

    async for chunk in target_app.astream(initial_state, stream_mode="updates"):
        for node_name, update in chunk.items():
            node_sequence.append(node_name)
            final_state.update(update)

            if node_name == "retrieve_mcp":
                retrieved_contexts = list(update.get("documents", []))
                tools_called.append(
                    {
                        "name": "search_knowledge_base",
                        "input_parameters": {"query": query, "top_k": 5},
                        "output_count": len(retrieved_contexts),
                    }
                )
            elif node_name == "grade_documents":
                graded_contexts = list(update.get("documents", []))
            elif node_name == "web_search":
                final_contexts = list(update.get("documents", []))
                tools_called.append(
                    {
                        "name": "tavily_web_search",
                        "input_parameters": {
                            "query": final_state.get("transformed_query") or query
                        },
                        "output_count": max(
                            0, len(final_contexts) - len(graded_contexts)
                        )
                        if final_state.get("confidence_score") == "AMBIGUOUS"
                        else len(final_contexts),
                    }
                )

    if not final_contexts:
        final_contexts = graded_contexts

    return {
        "query": query,
        "transformed_query": str(final_state.get("transformed_query", "")),
        "confidence_score": str(final_state.get("confidence_score", "")),
        "web_search_needed": bool(final_state.get("web_search_needed", False)),
        "retrieved_contexts": retrieved_contexts,
        "graded_contexts": graded_contexts,
        "final_contexts": final_contexts,
        "generation": str(final_state.get("generation", "")),
        "tools_called": tools_called,
        "node_sequence": node_sequence,
    }


def main() -> None:
    """Run a single CRAG query from the command line."""
    parser = argparse.ArgumentParser(description="Run a query through the CRAG agent.")
    parser.add_argument("query", help="Question to ask the Hybrid Search CRAG agent.")
    args = parser.parse_args()

    result = asyncio.run(
        crag_app.ainvoke(
            {
                "query": args.query,
                "transformed_query": "",
                "documents": [],
                "web_search_needed": False,
                "confidence_score": "",
                "generation": "",
                "retry_count": 0,
            }
        )
    )
    print(f"Confidence: {result['confidence_score']}")
    print(f"\nAnswer:\n{result['generation']}")


if __name__ == "__main__":
    main()
