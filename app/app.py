# Task 12: chat interface for the TravelCo assistant served on Model Serving.
# The app authenticates as its own service principal (Databricks Apps injects
# the credentials) and queries the endpoint whose name comes from app.yaml.
# No tokens or workspace URLs appear in this file.

import os

import mlflow.deployments
import streamlit as st

# the endpoint name comes from the app configuration, not from the code
ENDPOINT_NAME = os.environ["SERVING_ENDPOINT_NAME"]

# evidence types produced by the Task 9 agent, with display labels
EVIDENCE_LABELS = {
    "internal_data": "TravelCo data (bookings, payments, gold tables)",
    "internal_policy": "Internal policy documents",
    "external_research": "External research (Wikipedia, web search)",
}

# the conversation shown on the page: list of {"role", "content"} dicts
if "messages" not in st.session_state:
    st.session_state.messages = []


def send_to_endpoint(question):
    # one standalone question per request: the served graph keeps no memory
    client = mlflow.deployments.get_deploy_client("databricks")
    return client.predict(
        endpoint=ENDPOINT_NAME,
        inputs={"messages": [{"role": "user", "content": question}]},
    )


def parse_answer(response):
    # OpenAI-style answer when the endpoint has one, otherwise the raw model
    # output. the agent also reports agents, tools, evidence and errors.
    if "choices" in response:
        return response["choices"][0]["message"]
    return response["predictions"][0]["messages"][-1]


def error_message(error):
    # common endpoint failures, in words a user can act on
    text = str(error).lower()
    if "does not exist" in text or "404" in text:
        return "The assistant endpoint does not exist or is not deployed yet."
    if "permission" in text or "403" in text:
        return "The app's service principal has no CAN_QUERY permission on the endpoint."
    if "timeout" in text or "timed out" in text:
        return "The endpoint timed out before answering. Please try again."
    return f"The endpoint returned an error: {error}"


def show_answer(message):
    # answer first, then the trail the paper asks for: agents, tools, sources
    st.markdown(message.get("content") or "The assistant returned an empty answer.")

    agents = message.get("agents") or []
    tools = message.get("tools") or []
    st.markdown(f"**Agents used:** {', '.join(agents) if agents else 'not reported by the endpoint'}")
    st.markdown(f"**Tools used:** {', '.join(tools) if tools else 'not reported by the endpoint'}")

    for error in message.get("errors") or []:
        st.warning(f"A tool was unavailable or refused the request: {error}")

    evidence = message.get("evidence") or []
    if not evidence:
        st.info("No sources were reported for this answer.")
        return
    st.markdown("**Sources**")
    for evidence_type, label in EVIDENCE_LABELS.items():
        items = [item for item in evidence if item.get("type") == evidence_type]
        if not items:
            continue
        with st.expander(f"{label} ({len(items)})"):
            for item in items:
                source = item.get("source") or "unknown source"
                snippet = (item.get("content") or "").strip()[:300]
                st.markdown(f"- `{source}`")
                if snippet:
                    st.markdown(f"  {snippet}")


st.set_page_config(page_title="TravelCo Assistant")
st.title("TravelCo Assistant")
st.caption(
    "Bookings, payments, policies, destinations and approved research in one answer. "
    f"Endpoint: {ENDPOINT_NAME}"
)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question, e.g. a booking, a policy or a destination")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Asking the assistant..."):
                response = send_to_endpoint(question)
            message = parse_answer(response)
            show_answer(message)
            st.session_state.messages.append(
                {"role": "assistant", "content": message.get("content") or "(no answer)"}
            )
        except Exception as error:
            st.error(error_message(error))
