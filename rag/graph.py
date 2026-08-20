from langgraph.graph import END, START, StateGraph

from rag.nodes import (
    build_context,
    check_relevance,
    classify_query,
    direct_answer,
    fallback_answer,
    generate_answer,
    rerank_documents,
    retrieve_documents,
    route_after_classification,
    route_after_relevance_check,
)
from rag.state import RAGState


# ============================================================
# BUILD LANGGRAPH
# ============================================================

def build_graph():

    builder = StateGraph(RAGState)

    # Add nodes

    builder.add_node(
        "classify_query",
        classify_query
    )

    builder.add_node(
        "retrieve",
        retrieve_documents
    )

    builder.add_node(
        "rerank",
        rerank_documents
    )

    builder.add_node(
        "check_relevance",
        check_relevance
    )

    builder.add_node(
        "build_context",
        build_context
    )

    builder.add_node(
        "generate_answer",
        generate_answer
    )

    builder.add_node(
        "direct_answer",
        direct_answer
    )

    builder.add_node(
        "fallback",
        fallback_answer
    )

    # ============================================================
    # EDGES
    # ============================================================

    builder.add_edge(
        START,
        "classify_query"
    )

    builder.add_conditional_edges(
        "classify_query",

        route_after_classification,

        {
            "retrieve": "retrieve",

            "direct_answer": "direct_answer"
        }
    )

    builder.add_edge(
        "retrieve",
        "rerank"
    )

    builder.add_edge(
        "rerank",
        "check_relevance"
    )

    builder.add_conditional_edges(
        "check_relevance",

        route_after_relevance_check,

        {
            "build_context": "build_context",

            "fallback": "fallback"
        }
    )

    builder.add_edge(
        "build_context",
        "generate_answer"
    )

    builder.add_edge(
        "generate_answer",
        END
    )

    builder.add_edge(
        "direct_answer",
        END
    )

    builder.add_edge(
        "fallback",
        END
    )

    return builder.compile()


# Compile graph

graph = build_graph()


# ============================================================
# QUERY FUNCTION
# ============================================================

def ask_question(question: str):

    result = graph.invoke(
        {
            "question": question
        }
    )

    return result["answer"]
