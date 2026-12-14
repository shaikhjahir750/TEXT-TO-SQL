import os
import sys
import warnings
from typing import Any, Literal, Optional, TypedDict

import duckdb
import pandas as pd
import sqlglot
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from sqlglot import exp

try:
    from SqlAgent.database import DEFAULT_DB_PATH, SCHEMA_CATALOG, get_connection
except ImportError:
    from database import DEFAULT_DB_PATH, SCHEMA_CATALOG, get_connection

load_dotenv()

warnings.filterwarnings("ignore")

class RouteDecision(BaseModel):
    """
    decision routhing validation state using pydantic foe sql agent workflow
    """
    intent: Literal["data_query", "schema_help", "out_of_scope"] = Field(
        description=(
            "Classify the user's request: "
            "'data_query' if it requires querying business metrics, orders, customers, or products; "
            "'schema_help' if asking what tables, columns, or metrics exist; "
            "'out_of_scope' for unrelated general chat or unsupported actions."
        )
    )
    reasoning: str = Field(description="Brief explanation for the routing decision.")


class SchemaSelection(BaseModel):
    """
    schema selection node state or schema selection validation state for sql agent workflow  
    """
    selected_tables: list[str] = Field(
        description="Exact table names from the Star Schema needed to answer the question."
    )
    join_plan: str = Field(
        description="Brief note on how the selected fact and dimension tables join."
    )


class SQLGeneration(BaseModel):
    """
    Sql query generation state for sql agent or workflow 
    """
    thought_process: str = Field(
        description="Step-by-step logic: tables used, join keys, filters, aggregations, and edge-case checks."
    )
    sql_query: str = Field(
        description="Valid, read-only DuckDB SQL SELECT query. Do not include markdown fences."
    )

class AgentState(TypedDict):
    """
    Langgraph agent state defination with all the neccessary required fields in it 
    """
    question: str
    intent: Optional[str]
    linked_schema: Optional[str]
    thought_process: Optional[str]
    sql_query: Optional[str]
    validated_sql: Optional[str]
    query_result: Optional[list[dict[str, Any]]]
    error_message: Optional[str]
    retry_count: int
    max_retries: int
    final_answer: Optional[str]

# Initialize Gemini LLM (free-tier friendly model)
llm = ChatGoogleGenerativeAI(
    model="gemini-flash-lite-latest",
    temperature=0,
)
"""
LangGraph nodes 
"""
def router_node(state: AgentState) -> dict[str, Any]:
    """Node 1: Classifies intent before touching schema or database."""
    structured_llm = llm.with_structured_output(RouteDecision)
    prompt = (
        "You are the entry router for an Enterprise E-Commerce Analytics Assistant.\n"
        f"User Question: {state['question']}"
    )
    decision: RouteDecision = structured_llm.invoke(prompt)
    return {
        "intent": decision.intent,
        "error_message": None,
        "retry_count": 0,
    }


def extract_text_content(content: Any) -> str:
    """Extracts plain text from a string or structured LLM message content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return str(content)


def direct_reply_node(state: AgentState) -> dict[str, Any]:

    """
    Handles schema metadata questions or declines out-of-scope requests.
    """

    if state["intent"] == "schema_help":
        schema_overview = "\n".join(SCHEMA_CATALOG.values())
        response = llm.invoke(
            "Explain the available tables and metrics clearly based on this schema:\n"
            f"{schema_overview}\n\nUser Question: {state['question']}"
        )
        return {"final_answer": extract_text_content(response.content)}

    return {
        "final_answer": (
            "I can only answer analytical questions about the e-commerce Star Schema "
            "(orders, revenue, customers, products, and date trends). "
            "Please ask a business or data question!"
        )
    }


def schema_linker_node(state: AgentState) -> dict[str, Any]:
    """Node 2: Selects only relevant tables/columns to minimize prompt noise and hallucinations."""
    structured_llm = llm.with_structured_output(SchemaSelection)
    full_catalog = "\n".join(SCHEMA_CATALOG.values())
    prompt = (
        "Select only the tables required to answer the user's analytical question.\n"
        f"Available Schema:\n{full_catalog}\n\n"
        f"Question: {state['question']}"
    )
    selection: SchemaSelection = structured_llm.invoke(prompt)

    valid_tables = [t for t in selection.selected_tables if t in SCHEMA_CATALOG]
    if not valid_tables:
        valid_tables = list(SCHEMA_CATALOG.keys())

    linked_ddl = "\n".join(SCHEMA_CATALOG[t] for t in valid_tables)
    linked_context = f"Join Plan: {selection.join_plan}\n\n{linked_ddl}"
    return {"linked_schema": linked_context}


def sql_gen_node(state: AgentState) -> dict[str, Any]:
    """Node 3: Generates DuckDB SQL, incorporating prior error feedback on retries."""
    structured_llm = llm.with_structured_output(SQLGeneration)

    retry_context = ""
    if state.get("error_message"):
        retry_context = (
            f"\n--- PREVIOUS ATTEMPT FAILED (Retry {state['retry_count']}/{state['max_retries']}) ---\n"
            f"Previous SQL:\n{state.get('sql_query')}\n"
            f"Error Message:\n{state['error_message']}\n"
            "Fix the exact error above while keeping the query read-only and valid for DuckDB.\n"
        )

    prompt = (
        "You are a Senior Analytics Engineer writing DuckDB SQL.\n"
        "Rules:\n"
        "1. Write ONLY a single read-only SELECT (or WITH ... SELECT) query.\n"
        "2. Use exact column names and categorical values shown in the schema comments.\n"
        "3. Use explicit table aliases and clean GROUP BY / ORDER BY clauses.\n"
        "4. Exclude 'Cancelled' or 'Returned' orders ONLY if the user asks for completed/net sales, "
        "otherwise state or group by order_status clearly.\n\n"
        f"Schema Context:\n{state['linked_schema']}\n"
        f"{retry_context}\n"
        f"User Question: {state['question']}"
    )

    result: SQLGeneration = structured_llm.invoke(prompt)
    return {
        "thought_process": result.thought_process,
        "sql_query": result.sql_query.strip(),
        "error_message": None,
    }


def sql_guard_node(state: AgentState) -> dict[str, Any]:
    """Node 4: Deterministic AST security & syntax validation using sqlglot."""
    raw_sql = state.get("sql_query", "")
    retries = state.get("retry_count", 0)

    try:
        parsed_statements = sqlglot.parse(raw_sql, read="duckdb")
    except sqlglot.errors.ParseError as e:
        return {
            "error_message": f"SQL Syntax Error (sqlglot): {e}",
            "retry_count": retries + 1,
        }

    # Block empty or multi-statement payloads
    if len(parsed_statements) != 1 or parsed_statements[0] is None:
        return {
            "error_message": "Security Policy Violation: Exactly one SQL statement is allowed.",
            "retry_count": retries + 1,
        }

    ast = parsed_statements[0]

    # Allow only SELECT or UNION/INTERSECT/EXCEPT rooted in SELECT
    allowed_roots = (exp.Select, exp.Union, exp.Intersect, exp.Except)
    if not isinstance(ast, allowed_roots):
        return {
            "error_message": f"Security Policy Violation: Only SELECT queries are permitted (got {type(ast).__name__}).",
            "retry_count": retries + 1,
        }

    # Deep AST scan for forbidden mutating or file-access expressions
    forbidden_nodes = (
        exp.Insert,
        exp.Update,
        exp.Delete,
        exp.Drop,
        exp.Alter,
        exp.Create,
        exp.Command,
        exp.Copy,
    )
    for node in ast.walk():
        if isinstance(node, forbidden_nodes):
            return {
                "error_message": f"Security Policy Violation: Forbidden operation '{type(node).__name__}' detected.",
                "retry_count": retries + 1,
            }

    # Enforce a safe row limit if the LLM omitted LIMIT
    if isinstance(ast, exp.Select) and ast.args.get("limit") is None:
        ast = ast.limit(100)

    safe_sql = ast.sql(dialect="duckdb")
    return {
        "validated_sql": safe_sql,
        "error_message": None,
    }


def format_result_table(rows: Optional[list[dict[str, Any]]]) -> Optional[str]:
    """Formats query result rows as a pandas DataFrame table when rows are present."""
    if not rows:
        return None
    return pd.DataFrame(rows).to_string(index=False)


def execute_sql_node(state: AgentState) -> dict[str, Any]:
    """Node 5: Executes validated SQL against the persistent DuckDB file in read-only mode."""
    sql = state["validated_sql"]
    retries = state.get("retry_count", 0)

    try:
        with get_connection(DEFAULT_DB_PATH, read_only=True) as conn:
            df = conn.execute(sql).df()
        formatted_rows = df.to_dict(orient="records")
        return {
            "query_result": formatted_rows,
            "error_message": None,
        }
    except duckdb.Error as e:
        return {
            "error_message": f"DuckDB Execution Error: {e}",
            "retry_count": retries + 1,
        }


def synthesize_node(state: AgentState) -> dict[str, Any]:
    """Node 6: Generates the final business takeaway or gracefully reports failure."""
    if state.get("error_message"):
        return {
            "final_answer": (
                f"I could not generate a valid query after {state['retry_count']} attempts.\n"
                f"**Last Error:** `{state['error_message']}`\n"
                "Try rephrasing your question or specifying the exact metric/filter."
            )
        }

    rows = state.get("query_result", [])
    table_preview = format_result_table(rows) or "No rows returned."
    prompt = (
        "You are an Enterprise Data Analyst. Answer the user's question clearly using ONLY the SQL results below.\n"
        "- Summarize the key insight concisely without inventing data not present in the result set.\n"
        "- If 0 rows were returned, state that clearly and suggest checking filter criteria.\n\n"
        f"User Question: {state['question']}\n"
        f"Executed SQL:\n```sql\n{state['validated_sql']}\n```\n"
        f"Query Results ({len(rows)} rows):\n{table_preview}"
    )
    response = llm.invoke(prompt)
    return {"final_answer": extract_text_content(response.content)}

"""
Routing or conditional nodes of the workflow
"""
def route_after_classifier(state: AgentState) -> str:
    """
    This is a conditional edge function that is used to determine the next node to be executed based on the state of the current node.  
    """
    if state["intent"] == "data_query":
        return "schema_linker_node"
    return "direct_reply_node"


def route_after_guard(state: AgentState) -> str:
    """
    This is a conditional edge function that is used to determine the next node to be executed based on the state of the current node.  
    """
    if state.get("error_message") is None:
        return "execute_sql_node"
    if state["retry_count"] < state["max_retries"]:
        return "sql_gen_node"
    return "synthesize_node"


def route_after_execution(state: AgentState) -> str:
    """
    This is a conditional edge function that is used to determine the next node to be executed based on the state of the current node.
    """
    if state.get("error_message") is None:
        return "synthesize_node"
    if state["retry_count"] < state["max_retries"]:
        return "sql_gen_node"
    return "synthesize_node"


def build_text_to_sql_graph():
    """
    Connects the nodes and edges both conditional and non conditional edges into StateGraph.
    builds Langgraph workflow graph and compiles it
    """
    # graph initialization
    workflow = StateGraph(AgentState)
    # adding the nodes to the graph or workflow
    workflow.add_node("router_node", router_node)
    workflow.add_node("direct_reply_node", direct_reply_node)
    workflow.add_node("schema_linker_node", schema_linker_node)
    workflow.add_node("sql_gen_node", sql_gen_node)
    workflow.add_node("sql_guard_node", sql_guard_node)
    workflow.add_node("execute_sql_node", execute_sql_node)
    workflow.add_node("synthesize_node", synthesize_node)
    # adding conditional and non conditional edges to the graph in order to create connection in nodes
    workflow.add_edge(START, "router_node")

    workflow.add_conditional_edges(
        "router_node",
        route_after_classifier,
        {
            "schema_linker_node": "schema_linker_node",
            "direct_reply_node": "direct_reply_node",
        },
    )
    workflow.add_edge("direct_reply_node", END)

    workflow.add_edge("schema_linker_node", "sql_gen_node")
    workflow.add_edge("sql_gen_node", "sql_guard_node")

    workflow.add_conditional_edges(
        "sql_guard_node",
        route_after_guard,
        {
            "execute_sql_node": "execute_sql_node",
            "sql_gen_node": "sql_gen_node",
            "synthesize_node": "synthesize_node",
        },
    )

    workflow.add_conditional_edges(
        "execute_sql_node",
        route_after_execution,
        {
            "synthesize_node": "synthesize_node",
            "sql_gen_node": "sql_gen_node",
        },
    )

    workflow.add_edge("synthesize_node", END)

    return workflow.compile()

def run_query(app: Any, question: str) -> None:
    """Runs a single user question through the Text-to-SQL graph and prints the output."""
    result = app.invoke({
        "question": question,
        "retry_count": 0,
        "max_retries": 3,
    })
    print(f"INTENT: {result.get('intent')}")
    if result.get("validated_sql"):
        print(f"VALIDATED SQL:\n{result['validated_sql']}")
    table_output = format_result_table(result.get("query_result"))
    if table_output:
        print(f"\nRESULT TABLE:\n{table_output}")
    print(f"\nANSWER:\n{result['final_answer']}")


if __name__ == "__main__":
    app = build_text_to_sql_graph()

    if len(sys.argv) > 1:
        cli_question = " ".join(sys.argv[1:]).strip()
        if cli_question:
            run_query(app, cli_question)
        sys.exit(0)

    print("E-Commerce Text-to-SQL Assistant (type 'exit' or 'quit' to stop)")
    while True:
        try:
            user_question = input("\nAsk a question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_question:
            continue
        if user_question.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break

        print("\n" + "=" * 70)
        try:
            run_query(app, user_question)
        except Exception as exc:
            print(f"Error processing question: {exc}")