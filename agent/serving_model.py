# Task 11: the TravelCo assistant as a deployable model (models from code).
# MLflow runs this file when the model is loaded, in the notebook and in Model
# Serving alike: it configures the Task 9 agent, wraps it for chat input and
# output, and registers the wrapped graph as the model to serve.

import os
import sys

import mlflow
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.sql import StatementState
from langchain_core.runnables import RunnableLambda

# agent.py from Task 9 sits next to this file; put this folder FIRST on the
# search path so an 'agent' module inside the serving image cannot shadow it
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent


class WarehouseRow(dict):
    # what agent.py needs from a Spark Row: indexing and asDict()
    def asDict(self):
        return dict(self)


class WarehouseQueryResult:
    # what agent.py needs from a DataFrame: collect()
    def __init__(self, rows):
        self._rows = rows

    def collect(self):
        return self._rows


class WarehouseSql:
    # Model Serving has no SparkSession, so SQL runs on a SQL warehouse through
    # the statement execution API. agent.py only calls .sql(...).collect(), and
    # this class provides exactly that.
    def __init__(self, workspace_client, warehouse_id):
        self._client = workspace_client
        self._warehouse_id = warehouse_id

    def sql(self, sql):
        response = self._client.statement_execution.execute_statement(
            statement=sql,
            warehouse_id=self._warehouse_id,
            wait_timeout="50s",
        )
        state = response.status.state
        if state not in (StatementState.SUCCEEDED, StatementState.CLOSED):
            error = getattr(getattr(response.status, "error", None), "message", "unknown error")
            raise ValueError(f"warehouse query failed: {error}")
        columns = []
        if response.manifest is not None and response.manifest.schema is not None:
            columns = [column.name for column in response.manifest.schema.columns]
        rows = []
        result_data = getattr(response, "result", None)
        for values in (result_data.data_array if result_data else []) or []:
            rows.append(WarehouseRow(dict(zip(columns, values))))
        return WarehouseQueryResult(rows)


def connect_sql():
    # in the notebook a SparkSession exists; in Model Serving it does not, so
    # SQL goes through the SQL warehouse with the auth-passthrough token
    try:
        from pyspark.sql import SparkSession
        return SparkSession.builder.getOrCreate()
    except Exception:
        return WarehouseSql(WorkspaceClient(), os.environ["WAREHOUSE_ID"])


# settings arrive as environment variables from databricks.agents.deploy
settings = {
    "catalog": os.environ.get("CATALOG", "travel"),
    "as_of_date": os.environ.get("AS_OF_DATE", "2026-12-21"),
    "model_name": os.environ.get("MODEL_NAME", "databricks-meta-llama-3-3-70b-instruct"),
    "vector_index_name": os.environ.get("VECTOR_INDEX_NAME", "travel.ai.policy_chunks_index"),
    "top_k": int(os.environ.get("TOP_K", "3")),
    "booking_lookup_function": os.environ.get("BOOKING_LOOKUP_FUNCTION", "travel.ai.get_booking_summary"),
    "payment_lookup_function": os.environ.get("PAYMENT_LOOKUP_FUNCTION", "travel.ai.get_payment_position"),
    "wikipedia_tool_function": os.environ.get("WIKIPEDIA_TOOL_FUNCTION", "travel.ai.wikipedia_search"),
    "web_search_tool_function": os.environ.get("WEB_SEARCH_TOOL_FUNCTION", "travel.ai.web_search"),
    "web_search_secret_scope": "travel_tet",
}

agent.configure(settings, connect_sql())
travel_graph = agent.build_graph()


def answer_request(inputs):
    # serving may send either an OpenAI-style dict or a plain list of LangChain
    # message objects; run one request through the graph. the answer carries
    # what the Task 12 app displays: agents, tools, evidence, errors
    messages = inputs["messages"] if isinstance(inputs, dict) else inputs
    last_message = messages[-1]
    prompt = last_message["content"] if isinstance(last_message, dict) else last_message.content
    final_state = travel_graph.invoke(agent.new_state(prompt))
    tool_calls = final_state.get("tool_calls", [])
    agents_used = ["supervisor", "synthesize"]
    for call in tool_calls:
        if call["agent"] not in agents_used:
            agents_used.append(call["agent"])
    # the agent-framework output shape: the answer in messages, the rest in custom_outputs
    return {
        "messages": [{
            "role": "assistant",
            "content": final_state["final_answer"],
        }],
        "custom_outputs": {
            "agents": agents_used,
            "tools": [call["tool"] for call in tool_calls],
            "evidence": final_state.get("evidence", []),
            "errors": final_state.get("errors", []),
        },
    }


# models from code: this is the model MLflow loads and Model Serving invokes
mlflow.models.set_model(RunnableLambda(answer_request))
