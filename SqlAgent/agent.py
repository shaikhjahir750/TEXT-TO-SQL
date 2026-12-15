import os
import sys
import time
import uuid
import warnings
from typing import Any, Literal, Optional, Type, TypedDict, TypeVar

import duckdb
import pandas as pd
import sqlglot
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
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
    chat_summary: Optional[str]
    recent_turns: Optional[list[dict[str, Any]]]


MEMORY_WINDOW_SIZE = 4
SMALL_SCHEMA_THRESHOLD = 6
SchemaModelT = TypeVar("SchemaModelT", bound=BaseModel)


def _build_llm_clients() -> tuple[Optional[ChatGroq], Optional[ChatGoogleGenerativeAI]]:
    """Initializes fast Groq (primary) and Gemini (fallback) chat clients."""
    groq_client = (
        ChatGroq(
            model="openai/gpt-oss-20b",
            temperature=0,
            timeout=20,
            max_retries=2,
        )
        if os.getenv("GROQ_API_KEY")
        else None
    )
    gemini_client = (
        ChatGoogleGenerativeAI(
            model="gemini-flash-lite-latest",
            temperature=0,
            timeout=20,
            max_retries=2,
        )
        if (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))
        else None
    )
    return groq_client, gemini_client


groq_llm, gemini_llm = _build_llm_clients()
llm = groq_llm or gemini_llm or ChatGoogleGenerativeAI(
    model="gemini-flash-lite-latest",
    temperature=0,
    timeout=20,
    max_retries=2,
)


def _ordered_llms() -> list[Any]:
    """Returns configured LLM clients ordered by lowest latency first."""
    clients = [c for c in (groq_llm, gemini_llm) if c is not None]
    return clients or [llm]


def _invoke_text(prompt: str) -> str:
    """Invokes the fastest available LLM with automatic fallback, returning plain text."""
    last_exc: Optional[Exception] = None
    for client in _ordered_llms():
        try:
            response = client.invoke(prompt)
            return extract_text_content(response.content)
        except Exception as exc:
            last_exc = exc
    raise RuntimeError(f"All configured LLMs failed: {last_exc}") from last_exc


def _invoke_structured(schema: Type[SchemaModelT], prompt: str) -> SchemaModelT:
    """Invokes structured output on the fastest available LLM with fallback."""
    last_exc: Optional[Exception] = None
    for client in _ordered_llms():
        try:
            structured = (
                client.with_structured_output(schema, method="json_schema")
                if isinstance(client, ChatGroq)
                else client.with_structured_output(schema)
            )
            return structured.invoke(prompt)
        except Exception as exc:
            last_exc = exc
    raise RuntimeError(f"All configured LLMs failed: {last_exc}") from last_exc


def get_summary_llm() -> ChatGroq:
    """Returns the Groq LLM used to summarize evicted sliding-window turns."""
    return groq_llm or ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0,
        timeout=20,
        max_retries=2,
    )


def format_memory_context(state: AgentState) -> str:
    """Formats the Groq chat summary and recent sliding-window turns for prompts."""
    sections: list[str] = []
    chat_summary = (state.get("chat_summary") or "").strip()
    if chat_summary:
        sections.append(f"Summary of Earlier Conversation:\n{chat_summary}")

    recent_turns = state.get("recent_turns") or []
    if recent_turns:
        turn_lines: list[str] = []
        for idx, turn in enumerate(recent_turns, start=1):
            line = f"Turn {idx} User: {turn['question']}"
            if turn.get("validated_sql"):
                line += f"\nTurn {idx} SQL: {turn['validated_sql']}"
            if turn.get("answer"):
                answer_snippet = turn["answer"].strip().replace("\n", " ")
                if len(answer_snippet) > 300:
                    answer_snippet = answer_snippet[:297] + "..."
                line += f"\nTurn {idx} Assistant: {answer_snippet}"
            turn_lines.append(line)
        sections.append("Recent Conversation Window:\n" + "\n\n".join(turn_lines))

    return "\n\n".join(sections)


def summarize_evicted_turns(
    existing_summary: str,
    evicted_turns: list[dict[str, Any]],
) -> str:
    """Uses Groq to merge evicted conversation turns into a concise factual summary."""
    formatted_evicted: list[str] = []
    for turn in evicted_turns:
        entry = f"User: {turn['question']}"
        if turn.get("validated_sql"):
            entry += f"\nSQL: {turn['validated_sql']}"
        if turn.get("answer"):
            entry += f"\nAnswer: {turn['answer']}"
        formatted_evicted.append(entry)

    evicted_block = "\n\n---\n\n".join(formatted_evicted)
    prompt = (
        "You maintain long-term memory for an Enterprise E-Commerce Text-to-SQL Assistant.\n"
        "Update the running summary by incorporating ONLY the important analytical details from the evicted turns:\n"
        "- Key entities, segments, categories, time ranges, filters, and metrics discussed\n"
        "- Important SQL assumptions/constraints and key numerical findings\n"
        "- Ignore greetings, filler, or unrelated out-of-scope chatter\n"
        "- Keep the summary concise (bullet points or short sentences)\n\n"
        f"Existing Summary:\n{existing_summary or 'None'}\n\n"
        f"Evicted Turns to Merge:\n{evicted_block}"
    )

    try:
        response = get_summary_llm().invoke(prompt)
        summary = extract_text_content(response.content).strip()
        if summary:
            return summary
    except Exception as exc:
        print(f"[Memory Warning] Groq summarization failed ({exc}); using fallback summary.")

    fallback_lines = [existing_summary] if existing_summary else []
    for turn in evicted_turns:
        line = f"- Q: {turn['question']}"
        if turn.get("validated_sql"):
            line += f" | SQL: {turn['validated_sql']}"
        fallback_lines.append(line)
    return "\n".join(fallback_lines)


"""
LangGraph nodes 
"""
def router_node(state: AgentState) -> dict[str, Any]:
    """Node 1: Classifies intent and resets per-turn state before touching schema or DB."""
    memory_context = format_memory_context(state)
    memory_block = f"\nConversation Context:\n{memory_context}\n" if memory_context else ""
    prompt = (
        "You are the entry router for an Enterprise E-Commerce Analytics Assistant.\n"
        "If the user's question is a follow-up to a previous data query in the conversation context, "
        "classify it as 'data_query'.\n"
        f"{memory_block}\n"
        f"User Question: {state['question']}"
    )
    decision = _invoke_structured(RouteDecision, prompt)
    return {
        "intent": decision.intent,
        "linked_schema": None,
        "thought_process": None,
        "sql_query": None,
        "validated_sql": None,
        "query_result": None,
        "error_message": None,
        "retry_count": 0,
        "final_answer": None,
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
        memory_context = format_memory_context(state)
        memory_block = f"\nConversation Context:\n{memory_context}\n" if memory_context else ""
        answer = _invoke_text(
            "Summarize the available tables and key metrics concisely in short bullet points "
            "(keep it brief and easy to scan) based on this schema:\n"
            f"{schema_overview}\n{memory_block}\nUser Question: {state['question']}"
        )
        return {"final_answer": answer}

    return {
        "final_answer": (
            "I can only answer analytical questions about the e-commerce Star Schema "
            "(orders, revenue, customers, products, and date trends). "
            "Please ask a business or data question!"
        )
    }


def schema_linker_node(state: AgentState) -> dict[str, Any]:
    """Node 2: Links relevant tables; skips extra LLM round-trip for compact Star Schemas."""
    if len(SCHEMA_CATALOG) <= SMALL_SCHEMA_THRESHOLD:
        linked_ddl = "\n".join(SCHEMA_CATALOG.values())
        join_plan = (
            "Star Schema joins: fact_orders.customer_id = dim_customers.customer_id, "
            "fact_orders.product_id = dim_products.product_id, "
            "fact_orders.order_date = dim_date.full_date"
        )
        return {"linked_schema": f"Join Plan: {join_plan}\n\n{linked_ddl}"}

    full_catalog = "\n".join(SCHEMA_CATALOG.values())
    memory_context = format_memory_context(state)
    memory_block = f"\nConversation Context:\n{memory_context}\n" if memory_context else ""
    prompt = (
        "Select only the tables required to answer the user's analytical question "
        "(including any tables needed for follow-up context).\n"
        f"Available Schema:\n{full_catalog}\n"
        f"{memory_block}\n"
        f"Question: {state['question']}"
    )
    selection = _invoke_structured(SchemaSelection, prompt)

    valid_tables = [t for t in selection.selected_tables if t in SCHEMA_CATALOG]
    if not valid_tables:
        valid_tables = list(SCHEMA_CATALOG.keys())

    linked_ddl = "\n".join(SCHEMA_CATALOG[t] for t in valid_tables)
    linked_context = f"Join Plan: {selection.join_plan}\n\n{linked_ddl}"
    return {"linked_schema": linked_context}


def sql_gen_node(state: AgentState) -> dict[str, Any]:
    """Node 3: Generates DuckDB SQL, incorporating prior error feedback on retries."""
    retry_context = ""
    if state.get("error_message"):
        retry_context = (
            f"\n--- PREVIOUS ATTEMPT FAILED (Retry {state['retry_count']}/{state['max_retries']}) ---\n"
            f"Previous SQL:\n{state.get('sql_query')}\n"
            f"Error Message:\n{state['error_message']}\n"
            "Fix the exact error above while keeping the query read-only and valid for DuckDB.\n"
        )

    memory_context = format_memory_context(state)
    memory_block = f"\nConversation Context:\n{memory_context}\n" if memory_context else ""

    prompt = (
        "You are a Senior Analytics Engineer writing DuckDB SQL.\n"
        "Rules:\n"
        "1. Write ONLY a single read-only SELECT (or WITH ... SELECT) query.\n"
        "2. Use exact column names and categorical values shown in the schema comments.\n"
        "3. Use explicit table aliases and clean GROUP BY / ORDER BY clauses.\n"
        "4. Exclude 'Cancelled' or 'Returned' orders ONLY if the user asks for completed/net sales, "
        "otherwise state or group by order_status clearly.\n"
        "5. If the question is a follow-up (e.g. 'only Electronics', 'break that down by month'), "
        "build on the prior query/filters in the conversation context.\n\n"
        f"Schema Context:\n{state['linked_schema']}\n"
        f"{memory_block}"
        f"{retry_context}\n"
        f"User Question: {state['question']}"
    )

    result = _invoke_structured(SQLGeneration, prompt)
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


def _to_json_safe(val: Any) -> Any:
    """Converts pandas/numpy/date values into plain Python primitives for checkpointer safety."""
    if isinstance(val, (list, tuple)):
        return [_to_json_safe(item) for item in val]
    if isinstance(val, dict):
        return {k: _to_json_safe(v) for k, v in val.items()}
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(val, pd.Timestamp):
        if val.hour == 0 and val.minute == 0 and val.second == 0 and val.microsecond == 0:
            return val.strftime("%Y-%m-%d")
        return val.isoformat()
    if hasattr(val, "isoformat"):
        return val.isoformat()
    if hasattr(val, "item"):
        return val.item()
    return val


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
        formatted_rows = [
            {col: _to_json_safe(val) for col, val in row.items()}
            for row in df.to_dict(orient="records")
        ]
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
    memory_context = format_memory_context(state)
    memory_block = f"\nConversation Context:\n{memory_context}\n" if memory_context else ""
    prompt = (
        "You are an Enterprise Data Analyst. Answer the user's question clearly using ONLY the SQL results below.\n"
        "- Summarize the key takeaway in 1-3 concise sentences without inventing data not present in the result set.\n"
        "- Do not repeat a Markdown table because the pandas result table is already shown separately.\n"
        "- If 0 rows were returned, state that clearly and suggest checking filter criteria.\n\n"
        f"{memory_block}"
        f"User Question: {state['question']}\n"
        f"Executed SQL:\n```sql\n{state['validated_sql']}\n```\n"
        f"Query Results ({len(rows)} rows):\n{table_preview}"
    )
    answer = _invoke_text(prompt)
    return {"final_answer": answer}


def update_memory_node(state: AgentState) -> dict[str, Any]:
    """Node 7: Keeps a sliding window of 4 turns and summarizes evicted turns with Groq."""
    recent_turns = list(state.get("recent_turns") or [])
    chat_summary = state.get("chat_summary") or ""

    recent_turns.append({
        "question": state["question"],
        "intent": state.get("intent"),
        "validated_sql": state.get("validated_sql"),
        "answer": state.get("final_answer"),
    })

    if len(recent_turns) > MEMORY_WINDOW_SIZE:
        evicted_turns = recent_turns[:-MEMORY_WINDOW_SIZE]
        recent_turns = recent_turns[-MEMORY_WINDOW_SIZE:]
        chat_summary = summarize_evicted_turns(chat_summary, evicted_turns)

    return {
        "recent_turns": recent_turns,
        "chat_summary": chat_summary,
    }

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
    workflow.add_node("update_memory_node", update_memory_node)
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
    workflow.add_edge("direct_reply_node", "update_memory_node")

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

    workflow.add_edge("synthesize_node", "update_memory_node")
    workflow.add_edge("update_memory_node", END)

    return workflow.compile(checkpointer=MemorySaver())

def run_query(app: Any, question: str, thread_id: str = "default") -> dict[str, Any]:
    """Runs a single user question through the Text-to-SQL graph and prints the output."""
    started = time.perf_counter()
    result = app.invoke(
        {
            "question": question,
            "retry_count": 0,
            "max_retries": 3,
        },
        config={"configurable": {"thread_id": thread_id}},
    )
    elapsed = time.perf_counter() - started
    print(f"INTENT: {result.get('intent')}")
    if result.get("validated_sql"):
        print(f"VALIDATED SQL:\n{result['validated_sql']}")
    table_output = format_result_table(result.get("query_result"))
    if table_output:
        print(f"\nRESULT TABLE:\n{table_output}")
    print(f"\nANSWER:\n{result['final_answer']}")
    print(f"\n[Completed in {elapsed:.2f}s]")
    return result


if __name__ == "__main__":
    app = build_text_to_sql_graph()

    if len(sys.argv) > 1:
        cli_question = " ".join(sys.argv[1:]).strip()
        if cli_question:
            run_query(app, cli_question)
        sys.exit(0)

    session_thread_id = str(uuid.uuid4())
    print(
        "E-Commerce Text-to-SQL Assistant "
        "(commands: 'memory', 'clear', 'exit')"
    )
    while True:
        try:
            user_question = input("\nAsk a question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_question:
            continue
        cmd = user_question.lower()
        if cmd in {"exit", "quit", "q"}:
            print("Goodbye!")
            break
        if cmd in {"clear", "new"}:
            session_thread_id = str(uuid.uuid4())
            print("Started a new conversation session (memory cleared).")
            continue
        if cmd == "memory":
            snapshot = app.get_state({"configurable": {"thread_id": session_thread_id}})
            vals = snapshot.values if snapshot else {}
            turns = vals.get("recent_turns") or []
            summary = vals.get("chat_summary") or "None"
            print(f"\n[Sliding Window: {len(turns)}/{MEMORY_WINDOW_SIZE} turns]")
            print(f"[Groq Summary of Evicted Turns]\n{summary}")
            continue

        print("\n" + "=" * 70)
        try:
            run_query(app, user_question, thread_id=session_thread_id)
        except Exception as exc:
            print(f"Error processing question: {exc}")