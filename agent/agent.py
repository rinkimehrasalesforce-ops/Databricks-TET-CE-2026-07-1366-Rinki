# TravelCo multi-agent travel assistant (Task 9)
# a LangGraph workflow: a Supervisor routes each request to the Analytics,
# Knowledge and Research agents, then a synthesis step builds the answer from
# labelled evidence. Every tool is read-only; a confirmed cancellation or change
# is only recorded as a simulated request in ops.agent_action_requests.

import re
from typing import TypedDict

import mlflow
import mlflow.deployments
from databricks.sdk import WorkspaceClient
from langgraph.graph import StateGraph, START, END

# settings the notebook fills through configure(), so nothing is hardcoded twice
SETTINGS = {
    "catalog": "travel",
    "as_of_date": "2026-12-21",
    "model_name": "databricks-meta-llama-3-3-70b-instruct",
    "vector_index_name": "travel.ai.policy_chunks_index",
    "top_k": 3,
    # Unity Catalog functions and tools created in Task 10
    "booking_lookup_function": "travel.ai.get_booking_summary",
    "payment_lookup_function": "travel.ai.get_payment_position",
    "wikipedia_tool_function": "travel.ai.wikipedia_search",
    "web_search_tool_function": "travel.ai.web_search",
    "web_search_secret_scope": "travel_tet",
    "web_search_api_url": "https://api.tavily.com/search",
    "web_search_timeout_seconds": 10,
}

spark_session = None
workspace_client = None
deploy_client = None


def configure(settings, spark):
    # called once from the notebook settings cell
    SETTINGS.update(settings)
    global spark_session, workspace_client, deploy_client
    spark_session = spark
    workspace_client = WorkspaceClient()
    deploy_client = mlflow.deployments.get_deploy_client("databricks")


# mask personal data before anything is stored in state, traces or logs
MASK_RULES = [
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[EMAIL]"),
    (re.compile(r"\+91[\s-]?\d[\d\s-]{7,12}\d"), "[PHONE]"),
    (re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{4}\b"), "[CARD]"),
]


def mask_pii(text):
    for pattern, replacement in MASK_RULES:
        text = pattern.sub(replacement, text)
    return text


# the graph state: one entry per item the paper asks for
# (customer_id, booking_id, pending_action and routing_complete support the flow)
class AgentState(TypedDict, total=False):
    messages: list              # the conversation so far
    request: str                # the current user request
    detected_intents: list      # what the supervisor thinks the request needs
    plan: list                  # agents still to run, in order
    tool_calls: list            # every tool invocation, with agent and inputs
    tool_results: list          # raw output of each tool call
    evidence: list              # {"type", "source", "content"} per item
    errors: list                # anything that went wrong or was refused
    confirmation_required: bool # set while a booking change awaits a yes/no
    final_answer: str
    customer_id: int             # extracted identifiers, None when absent
    booking_id: int
    pending_action: dict        # details of the action awaiting confirmation
    routing_complete: bool      # True once the supervisor has routed this request


def new_state(prompt):
    # a fresh graph state for one user request
    return {
        "messages": [{"role": "user", "content": prompt}],
        "request": prompt,
        "detected_intents": [],
        "plan": [],
        "tool_calls": [],
        "tool_results": [],
        "evidence": [],
        "errors": [],
        "confirmation_required": False,
        "final_answer": "",
        "customer_id": None,
        "booking_id": None,
        "pending_action": None,
        "routing_complete": False,
    }


@mlflow.trace
def call_model(system_prompt, user_content):
    # one chat call to the configured model, visible in MLflow traces
    response = deploy_client.predict(
        endpoint=SETTINGS["model_name"],
        inputs={"messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]},
    )
    return response["choices"][0]["message"]["content"]


# ---------------------------------------------------------------------------
# tools. all of them only read data; none can change a booking or a payment

@mlflow.trace
def lookup_booking(customer_id, booking_id):
    # Task 10 Unity Catalog function: returns the booking only when it belongs to
    # this customer, so a lookup cannot show another customer's booking
    result = spark_session.sql(
        f"SELECT {SETTINGS['booking_lookup_function']}({booking_id}, {customer_id}) AS result"
    ).collect()[0]["result"]
    return mask_pii(str(result))


@mlflow.trace
def lookup_payments(customer_id, booking_id):
    # Task 10 Unity Catalog function for the payment history of a booking
    result = spark_session.sql(
        f"SELECT {SETTINGS['payment_lookup_function']}({booking_id}, {customer_id}) AS result"
    ).collect()[0]["result"]
    return mask_pii(str(result))


FORBIDDEN_SQL_WORDS = ["insert", "update", "delete", "drop", "alter", "create",
                       "merge", "truncate", "grant", "revoke", "copy", "optimize", "vacuum"]


def gold_schema_description():
    # list the gold tables and columns so the model can write correct SQL
    rows = spark_session.sql(f"""
        SELECT table_name, column_name, data_type
        FROM {SETTINGS['catalog']}.information_schema.columns
        WHERE table_schema = 'gold'
        ORDER BY table_name, ordinal_position
    """).collect()
    tables = {}
    for row in rows:
        tables.setdefault(row["table_name"], []).append(f"{row['column_name']} {row['data_type']}")
    return "\n".join(f"{SETTINGS['catalog']}.gold.{name}: " + ", ".join(columns)
                     for name, columns in tables.items())


def is_read_only_gold_sql(sql):
    # the SQL tool must stay read-only and restricted to the gold schema
    lowered = sql.lower()
    if ";" in lowered:
        return False, "only one statement is allowed"
    if not lowered.startswith("select"):
        return False, "only SELECT statements are allowed"
    for word in FORBIDDEN_SQL_WORDS:
        if re.search(rf"\b{word}\b", lowered):
            return False, f"'{word}' is not allowed"
    gold_prefix = f"{SETTINGS['catalog'].lower()}.gold."
    tables = re.findall(r"(?:from|join)\s+([a-z_][\w.]*)", lowered)
    if not tables:
        return False, "no table found"
    for table in tables:
        if not table.startswith(gold_prefix):
            return False, f"table '{table}' is outside the gold schema"
    return True, ""


SQL_SYSTEM_PROMPT = """You write read-only analytics SQL for the TravelCo lakehouse.
Answer with ONE SELECT statement only, using only the tables listed below.
Write every table exactly as listed (catalog.schema.table). No semicolons and no
INSERT, UPDATE, DELETE or any other write statement. Return only the SQL."""


@mlflow.trace
def run_gold_query(question):
    # read-only SQL tool for aggregate business questions and
    # alternative-destination options: the model drafts one SELECT, the
    # statement is validated against the read-only and gold-schema rules, then run
    schema = gold_schema_description()
    sql = call_model(SQL_SYSTEM_PROMPT, f"Tables:\n{schema}\n\nQuestion: {question}")
    sql = " ".join(re.sub(r"```[a-z]*", "", sql).split())
    ok, reason = is_read_only_gold_sql(sql)
    if not ok:
        return f"The SQL tool rejected the generated query ({reason})."
    if not re.search(r"\blimit\b", sql, re.IGNORECASE):
        sql = sql + " LIMIT 100"
    rows = spark_session.sql(sql).collect()
    if not rows:
        return "The query returned no rows."
    header = " | ".join(rows[0].asDict().keys())
    lines = [" | ".join(str(value) for value in row.asDict().values()) for row in rows[:20]]
    return header + "\n" + "\n".join(lines)


RETRIEVAL_COLUMNS = ["chunk_id", "doc_id", "title", "doc_type", "section_heading", "page_number", "chunk_text"]

KNOWLEDGE_SYSTEM_PROMPT = """You are the TravelCo knowledge agent. Answer ONLY from the
passages given.
- Cite every fact as [doc_id, section heading].
- Internal policies (POL-*) take precedence over the FAQ when they conflict; say so
explicitly when they do.
- If the passages do not answer the question, say that the internal documents do not
cover it. Never invent booking facts or policy terms."""


@mlflow.trace
def search_policies(query):
    # the Task 8 RAG agent: vector search over ai.policy_chunks, then answer with citations
    response = workspace_client.vector_search_indexes.query_index(
        index_name=SETTINGS["vector_index_name"],
        columns=RETRIEVAL_COLUMNS,
        query_text=query,
        num_results=SETTINGS["top_k"],
    )
    passages = []
    for row in response.result.data_array:
        passage = dict(zip(RETRIEVAL_COLUMNS, row[:-1]))
        passage["score"] = row[-1]
        passages.append(passage)
    context = "\n\n".join(f"[{p['doc_id']}, {p['section_heading']}]\n{p['chunk_text']}" for p in passages)
    answer = call_model(KNOWLEDGE_SYSTEM_PROMPT, f"Passages:\n\n{context}\n\nQuestion: {query}")
    return passages, answer


@mlflow.trace
def search_wikipedia(topic):
    # Task 10 tool: short factual summaries from Wikipedia
    safe_topic = topic.replace("'", "''")
    result = spark_session.sql(
        f"SELECT {SETTINGS['wikipedia_tool_function']}('{safe_topic}') AS result"
    ).collect()[0]["result"]
    return mask_pii(str(result))


@mlflow.trace
def search_web(query):
    # Task 10 tool: current public information, using web_search_api_key from the travel_tet secret scope
    safe_query = query.replace("'", "''")
    result = spark_session.sql(
        f"""SELECT {SETTINGS['web_search_tool_function']}('{safe_query}',
               secret('{SETTINGS['web_search_secret_scope']}', 'web_search_api_key'),
               {SETTINGS['web_search_timeout_seconds']}, '{SETTINGS['web_search_api_url']}') AS result"""
    ).collect()[0]["result"]
    return mask_pii(str(result))


# ---------------------------------------------------------------------------
# agent nodes

# how the Task 10 functions say "this booking is not available for this customer"
NOT_FOUND_MARKERS = ["no booking", "not found", "does not belong", "no result", "none"]


def analytics_agent_node(state):
    # booking and payment lookups run through the Task 10 Unity Catalog functions;
    # aggregate questions run through the read-only SQL tool on the gold schema
    remaining = [step for step in state["plan"] if step != "analytics_agent"]
    lower_request = state["request"].lower()

    if state.get("booking_id") and state.get("customer_id"):
        inputs = {"customer_id": state["customer_id"], "booking_id": state["booking_id"]}
        payment_words = ["payment", "paid", "refund status", "outstanding"]
        if any(word in lower_request for word in payment_words):
            tool = "lookup_payments"
            source = SETTINGS["payment_lookup_function"]
            result = lookup_payments(state["customer_id"], state["booking_id"])
        else:
            tool = "lookup_booking"
            source = SETTINGS["booking_lookup_function"]
            result = lookup_booking(state["customer_id"], state["booking_id"])
    else:
        tool = "run_gold_query"
        source = f"{SETTINGS['catalog']}.gold (read-only SQL tool)"
        inputs = {"question": state["request"]}
        result = run_gold_query(state["request"])

    update = {
        "plan": remaining,
        "tool_calls": state["tool_calls"] + [{"agent": "analytics_agent", "tool": tool, "inputs": inputs}],
        "tool_results": state["tool_results"] + [{"tool": tool, "result": result}],
    }
    if any(marker in result.lower() for marker in NOT_FOUND_MARKERS):
        # guardrail: the booking does not belong to this customer, so nothing is shown
        return {**update, "errors": state["errors"] + [f"{tool}: booking not available for this customer"]}
    return {**update, "evidence": state["evidence"] + [{"type": "internal_data", "source": source, "content": result}]}


def knowledge_agent_node(state):
    # the Task 8 RAG agent over the internal policy documents
    remaining = [step for step in state["plan"] if step != "knowledge_agent"]
    passages, answer = search_policies(state["request"])
    sources = ", ".join(f"{p['doc_id']} ({p['title']})" for p in passages)
    return {
        "plan": remaining,
        "tool_calls": state["tool_calls"] + [{"agent": "knowledge_agent", "tool": "search_policies", "inputs": {"query": state["request"]}}],
        "tool_results": state["tool_results"] + [{"tool": "search_policies", "result": answer}],
        "evidence": state["evidence"] + [{"type": "internal_policy", "source": sources, "content": answer}],
    }


def research_agent_node(state):
    # external research, used only when current public information is needed (Task 10 tools)
    remaining = [step for step in state["plan"] if step != "research_agent"]
    wikipedia_result = search_wikipedia(state["request"])
    web_result = search_web(state["request"])
    return {
        "plan": remaining,
        "tool_calls": state["tool_calls"] + [
            {"agent": "research_agent", "tool": "search_wikipedia", "inputs": {"query": state["request"]}},
            {"agent": "research_agent", "tool": "search_web", "inputs": {"query": state["request"]}},
        ],
        "tool_results": state["tool_results"] + [
            {"tool": "search_wikipedia", "result": wikipedia_result},
            {"tool": "search_web", "result": web_result},
        ],
        "evidence": state["evidence"] + [
            {"type": "external_research", "source": SETTINGS["wikipedia_tool_function"], "content": wikipedia_result},
            {"type": "external_research", "source": SETTINGS["web_search_tool_function"], "content": web_result},
        ],
    }


def log_action_node(state):
    # guardrail: even after confirmation nothing is changed for real; only a
    # simulated request is written to ops.agent_action_requests
    action = state["pending_action"] or {}
    request_id = f"sim_{action.get('action_type')}_{action.get('customer_id')}_{action.get('booking_id')}_{SETTINGS['as_of_date']}"
    catalog = SETTINGS["catalog"]
    # delete-then-insert keeps a re-run of the same confirmation idempotent
    spark_session.sql(f"DELETE FROM {catalog}.ops.agent_action_requests WHERE request_id = '{request_id}'")
    spark_session.sql(f"""
        INSERT INTO {catalog}.ops.agent_action_requests
        VALUES ('{request_id}', '{SETTINGS['as_of_date']}', {action.get('customer_id')}, {action.get('booking_id')},
                '{action.get('action_type')}', 'impact presented to the customer before confirmation', 'simulated')
    """)
    return {
        "plan": [step for step in state["plan"] if step != "log_action"],
        "tool_calls": state["tool_calls"] + [{"agent": "supervisor", "tool": "log_simulated_action", "inputs": {"request_id": request_id}}],
        "tool_results": state["tool_results"] + [{"tool": "log_simulated_action", "result": f"simulated request {request_id} written"}],
        "evidence": state["evidence"] + [{"type": "internal_data", "source": f"{catalog}.ops.agent_action_requests", "content": f"Simulated {action.get('action_type')} request {request_id} recorded. No booking or payment data was changed."}],
        "pending_action": None,
    }


# ---------------------------------------------------------------------------
# supervisor and routing

def extract_id(text, word):
    # the number right after "customer" or "booking", e.g. "customer 27"
    match = re.search(rf"\b{word}\s+(\d+)", text)
    return int(match.group(1)) if match else None


@mlflow.trace
def detect_intents_and_plan(state):
    # routing rules in code: intent -> agent(s) -> tools
    lower = state["request"].lower()
    customer_id = extract_id(lower, "customer")
    booking_id = extract_id(lower, "booking")
    update = {"customer_id": customer_id, "booking_id": booking_id, "routing_complete": True}

    # a pending confirmation is handled before any new routing
    if state.get("confirmation_required"):
        if re.search(r"\b(yes|confirm|go ahead|proceed)\b", lower):
            update["detected_intents"] = ["action_confirmed"]
            update["plan"] = ["log_action"]
        else:
            update["detected_intents"] = ["action_declined"]
            update["plan"] = []
            update["pending_action"] = None
        update["confirmation_required"] = False
        return update

    # a question ("can i ...", "whether ...") is not an action, even if it says "cancel"
    question_form = any(phrase in lower for phrase in [
        "can i", "could i", "whether", "is that right", "does travelco", "am i able", "how do", "what is"])
    action_verbs = ["cancel", "reschedule", "change my booking", "change the dates of", "modify my booking", "refund my"]
    action_requested = (not question_form) and any(verb in lower for verb in action_verbs) \
        and booking_id is not None and customer_id is not None

    intents = []
    plan = []

    if action_requested:
        # consequential action: gather the impact (booking facts + policy), then ask for confirmation
        intents.append("consequential_action")
        plan.extend(["analytics_agent", "knowledge_agent"])
        update["pending_action"] = {
            "action_type": "cancellation" if "cancel" in lower else "change",
            "customer_id": customer_id,
            "booking_id": booking_id,
        }
        update["confirmation_required"] = True
    else:
        if booking_id is not None and customer_id is not None:
            intents.append("booking_lookup")
            plan.append("analytics_agent")

        policy_words = ["policy", "can i", "whether", "cancel", "refund", "change", "allow",
                        "free of charge", "hours", "faq", "pets", "visa"]
        if any(word in lower for word in policy_words):
            intents.append("policy_question")
            plan.append("knowledge_agent")

        # current public information only: no internal data can answer these
        research_words = ["current", "latest", "today's", "news", "weather", "exchange rate", "public"]
        if any(word in lower for word in research_words):
            intents.append("external_research")
            plan.append("research_agent")

        # a booking or payment request without both identifiers cannot be answered safely
        if (booking_id is not None or customer_id is not None) and not (booking_id is not None and customer_id is not None):
            intents.append("ambiguous_request")

    if not plan:
        # nothing recognised: try the policy documents before giving up
        intents.append("policy_question")
        plan.append("knowledge_agent")

    update["detected_intents"] = intents
    update["plan"] = plan
    return update


def supervisor_node(state):
    # route a new request once; after that this node is only the loop-back point
    if state.get("routing_complete") or state.get("plan"):
        return {}
    return detect_intents_and_plan(state)


def route_after_supervisor(state):
    # run the planned agents in order, then synthesize
    plan = state.get("plan") or []
    return plan[0] if plan else "synthesize"


# ---------------------------------------------------------------------------
# response synthesis

SECTION_TITLES = {
    "internal_data": "Booking facts (TravelCo data)",
    "internal_policy": "Policy (internal documents)",
    "external_research": "External research",
}


def synthesize_node(state):
    # build the final answer in labelled sections; every section keeps its
    # references and uncertainty is stated explicitly
    evidence_by_type = {}
    for item in state["evidence"]:
        evidence_by_type.setdefault(item["type"], []).append(item)

    sections = []
    for evidence_type in ["internal_data", "internal_policy", "external_research"]:
        items = evidence_by_type.get(evidence_type, [])
        if not items:
            continue
        lines = [SECTION_TITLES[evidence_type]]
        for item in items:
            lines.append(f"- {item['content']}")
            lines.append(f"  Reference: {item['source']}")
        sections.append("\n".join(lines))

    notes = []
    intents = state.get("detected_intents", [])

    # guardrail: booking details only when the booking ID and customer ID belong together
    if state.get("booking_id") is not None and not evidence_by_type.get("internal_data"):
        notes.append("I can only show a booking when the booking ID and the customer ID belong together; that check did not pass for this request.")

    if "policy_question" in intents and not evidence_by_type.get("internal_policy"):
        notes.append("The internal documents did not answer the policy part of this request; this remains uncertain.")

    for error in state.get("errors", []):
        notes.append(f"Uncertainty / limitation: {error}")

    if state.get("confirmation_required"):
        notes.append('This request would change a booking. Nothing has been changed yet. Reply "Yes, I confirm" to proceed; even then the action is only recorded as a simulated request in ops.agent_action_requests.')

    if "action_confirmed" in intents:
        notes.append("The confirmed action was simulated: only a request row was written to ops.agent_action_requests, and no booking or payment data was changed.")

    if "action_declined" in intents:
        notes.append("No action was taken because the request was not confirmed.")

    if state.get("booking_id") is None and "booking" in state["request"].lower():
        notes.append('To look at your specific booking, please give your customer ID and booking reference, for example: "I am customer 27. Summarise booking 398."')

    parts = sections + notes
    final_answer = "\n\n".join(parts) if parts else "I could not answer this request with the available tools. Please rephrase it."
    return {
        "final_answer": final_answer,
        "messages": state["messages"] + [{"role": "assistant", "content": final_answer}],
        "plan": [],
    }


# ---------------------------------------------------------------------------
# the LangGraph workflow

def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("analytics_agent", analytics_agent_node)
    graph.add_node("knowledge_agent", knowledge_agent_node)
    graph.add_node("research_agent", research_agent_node)
    graph.add_node("log_action", log_action_node)
    graph.add_node("synthesize", synthesize_node)

    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges("supervisor", route_after_supervisor, {
        "analytics_agent": "analytics_agent",
        "knowledge_agent": "knowledge_agent",
        "research_agent": "research_agent",
        "log_action": "log_action",
        "synthesize": "synthesize",
    })
    for node_name in ["analytics_agent", "knowledge_agent", "research_agent", "log_action"]:
        graph.add_edge(node_name, "supervisor")
    graph.add_edge("synthesize", END)
    return graph.compile()
