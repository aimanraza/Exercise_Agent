from __future__ import annotations

import io
import os
import uuid
from typing import Optional, TypedDict

import streamlit as st
from PIL import Image
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_groq import ChatGroq

# --- LangGraph imports ---
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
# Checkpointer:
try:
    from langgraph.checkpoint.sqlite import SqliteSaver  # from langgraph-checkpoint-sqlite
    _SQLITE_AVAILABLE = True
except Exception:

    from langgraph.checkpoint.memory import InMemorySaver as _MemorySaver
    _SQLITE_AVAILABLE = False


from dotenv import load_dotenv
load_dotenv()

import os
os.environ["GROQ_API_KEY"] = "Your-API-Key"

# ---------------------------
# Graph state
# ---------------------------
class AppState(TypedDict, total=False):
    image1_bytes: Optional[bytes]
    image2_bytes: Optional[bytes]
    result_text: Optional[str]


# ---------------------------
# Agent nodes
# ---------------------------
def asker_agent(state: AppState) -> dict:
    """Interrupt until both images are present in state."""
    if not state.get("image1_bytes") or not state.get("image2_bytes"):

        interrupt("Please upload two images (PNG/JPG) to continue.")

    return {}


import Evaluate_pose
def processor_agent(state: AppState) -> dict:

    b1 = state.get("image1_bytes")
    b2 = state.get("image2_bytes")
    if not b1 or not b2:
        return {"result_text": "No images found in state."}

    im1 = Image.open(io.BytesIO(b1)).convert("RGB")
    im2 = Image.open(io.BytesIO(b2)).convert("RGB")

    # Baseline analysis
    local_summary = Evaluate_pose.process_image(state)


    # Groq summary
    llm_summary = None
    if _GROQ_AVAILABLE and os.environ.get("GROQ_API_KEY"):
        try:
            model = ChatGroq(model="llama3-8b-8192", temperature=0.2)
            prompt = (
                "Summarize the differences and similarities between two images based on these stats.\n\n"
                f"{local_summary}\n\n"
                "Make it one brief paragraph."
            )
            resp = model.invoke(prompt)
            llm_summary = resp.content if hasattr(resp, "content") else str(resp)
        except Exception as e:
            llm_summary = f"(Groq unavailable, using local summary) {e}"

    result_text = llm_summary or local_summary
    return {"result_text": result_text}



# ---------------------------
# Build graph
# ---------------------------
def build_graph():
    builder = StateGraph(AppState)
    builder.add_node("asker", asker_agent)
    builder.add_node("processor", processor_agent)
    builder.add_edge(START, "asker")
    builder.add_edge("asker", "processor")
    builder.add_edge("processor", END)

    conn = sqlite3.connect("checkpoints.sqlite3", check_same_thread=False)
    saver = SqliteSaver(conn)
    graph = builder.compile(checkpointer=saver)

    return graph


graph = build_graph()



# ---------------------------
# Streamlit UI
# ---------------------------
st.set_page_config(page_title="LangGraph: interrupt + 2 agents", page_icon="🕸️")

st.title("🕸️ LangGraph demo: two agents + interrupt + Streamlit")
st.caption(
    "Asker agent interrupts to request two images. Processor agent analyzes them. "
    "Imports use `langgraph.types.interrupt` and `Command`, with a persistent checkpointer."
)

# A stable thread_id per browser session
if "thread_config" not in st.session_state:
    st.session_state.thread_config = {
        "configurable": {"thread_id": str(uuid.uuid4())}
    }

# Kick off the graph to create a pending interrupt (if not already)
if "started" not in st.session_state:
    st.session_state.started = True
    # Stream once; we expect an interrupt from the asker node
    try:
        for chunk in graph.stream({}, st.session_state.thread_config):
            if "__interrupt__" in chunk:
                # We can read the message if desired:
                # interrupt_obj = chunk["__interrupt__"][0]  # has .value and .id
                break
    except Exception as e:
        st.error(f"Failed to start graph: {e}")

with st.form("upload_form"):
    st.subheader("Upload two images")
    col1, col2 = st.columns(2)
    with col1:
        file1 = st.file_uploader("Image 1", type=["png", "jpg", "jpeg"], key="up1")
    with col2:
        file2 = st.file_uploader("Image 2", type=["png", "jpg", "jpeg"], key="up2")
    submitted = st.form_submit_button("Process images")

if submitted:
    if not file1 or not file2:
        st.warning("Please upload both images.")
    else:
        # Read as bytes; update state and resume the interrupt
        img1_bytes = file1.read()
        img2_bytes = file2.read()

        try:
            # Update graph state + resume the pending interrupt
            cmd = Command(
                update={"image1_bytes": img1_bytes, "image2_bytes": img2_bytes},
                resume="uploads provided",
            )
            for _ in graph.stream(cmd, st.session_state.thread_config):
                pass
        except Exception as e:
            st.error(f"Resume failed: {e}")

# Fetch current state to display results if available
try:
    snapshot = graph.get_state(st.session_state.thread_config)
    values = getattr(snapshot, "values", {}) or {}
except Exception:
    values = {}

if values.get("result_text"):
    st.success("Processor agent result")
    st.text(values["result_text"])

    # Preview the images (from current upload widgets if present)
    show1 = file1 or None
    show2 = file2 or None
    # If not in current widget context, you could reconstruct from bytes in values.

st.divider()
col_a, col_b = st.columns([1, 1])
with col_a:
    if st.button("🔁 New session"):
        # New thread_id, clean slate (keeps the same SQLite DB file)
        st.session_state.thread_config = {
            "configurable": {"thread_id": str(uuid.uuid4())}
        }
        st.session_state.pop("started", None)
        st.rerun()
with col_b:
    st.caption(
        "Tip: if you didn’t set OPENAI_API_KEY, the app uses a local summary instead of an LLM."
    )

