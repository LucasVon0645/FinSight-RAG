import os
import shutil
import uuid
from html import escape
import gradio as gr
from langchain_core.messages import AIMessage, HumanMessage

from finsight_rag.logging_config import configure_logging, logger
from finsight_rag.agent.utils import extract_text_content

configure_logging()

import finsight_rag.agent.agent as agent
from finsight_rag.utils import get_local_pdfs_dir, list_local_pdfs, get_pdf_path

vector_store_wrapper = agent.vector_store_wrapper
PDF_DIR = get_local_pdfs_dir()


def render_assistant_message(answer: str, sources: str = "") -> str:
    """Render an answer with its sources in a per-message disclosure."""
    answer_html = escape(answer or "").replace("\n", "<br>")
    if not sources:
        return answer_html

    sources_html = escape(sources).replace("\n", "<br>")
    return (
        f'<div class="finsight-answer">{answer_html}</div>'
        '<details class="finsight-sources">'
        '<summary>Sources</summary>'
        f'<div class="finsight-source-content">{sources_html}</div>'
        "</details>"
    )


def _build_thread_choices() -> tuple[list[tuple[str, str]], str | None]:
    """Build (label, thread_id) choices for the recent chats dropdown."""
    recent = agent.list_recent_threads(limit=5)
    choices = [(item["label"], item["thread_id"]) for item in recent]
    default_val = choices[0][1] if choices else None
    return choices, default_val


def load_selected_chat(selected_thread_id: str | None, current_thread_id: str):
    """Load a persisted conversation into the chatbot so the user can resume it."""
    if not selected_thread_id:
        return gr.update(), "—", current_thread_id

    values = agent.load_thread_state(selected_thread_id)
    msgs = values.get("messages") or []

    ui_history = []
    for m in msgs:
        text = extract_text_content(m.content)
        if not text:
            continue
        if isinstance(m, HumanMessage):
            ui_history.append({"role": "user", "content": text})
        elif isinstance(m, AIMessage):
            ui_history.append({"role": "assistant", "content": render_assistant_message(text)})

    debug_text = f"**thread_id:** `{selected_thread_id}`\n\nResumed persisted conversation."
    return ui_history, debug_text, selected_thread_id


def call_agent(message: str, history, thread_id: str):
    """Call the RAG agent using persistent thread state."""
    history = history or []
    clean_message = (message or "").strip()
    if not clean_message:
        return "", history, "—", thread_id, gr.update()

    logger.info("UI request started thread_id={} question={}", thread_id, clean_message[:120])

    output = agent.invoke_agent(query=clean_message, thread_id=thread_id)
    answer = output.get("answer", "")
    sources = output.get("sources", "")
    route_mode = output.get("route_mode")

    debug_md = []
    if thread_id:
        debug_md.append(f"**thread_id:** `{thread_id}`")
    if route_mode:
        debug_md.append(f"**route_mode:** `{route_mode}`")
    if output.get("route_reasoning"):
        debug_md.append(f"**route_reasoning:** {output['route_reasoning']}")
    if route_mode == "multihop_rag":
        hop = output.get("hop")
        notes = output.get("notes", [])
        subquestions = output.get("subquestions", [])
        reasonings = output.get("reasonings", [])
        if hop is not None:
            debug_md.append(f"**hop:** {hop}")
        if reasonings:
            debug_md.append(
                "**planning_reasonings:**\n"
                + "\n".join([f"- {reasoning}" for reasoning in reasonings])
            )
        if subquestions:
            debug_md.append("**subquestions:**\n" + "\n".join([f"- {s}" for s in subquestions]))
        if notes:
            debug_md.append("**notes:**\n" + "\n".join([f"{s}" for s in notes]))
    debug_text = "\n\n".join(debug_md) if debug_md else "—"

    history = history + [
        {"role": "user", "content": clean_message},
        {"role": "assistant", "content": render_assistant_message(answer, sources)},
    ]

    choices, _ = _build_thread_choices()
    updated_dropdown = gr.Dropdown(choices=choices, value=thread_id)

    logger.info("UI request completed thread_id={} route_mode={}", thread_id, route_mode or "unknown")
    return "", history, debug_text, thread_id, updated_dropdown


def reset_conversation():
    """Start a new conversation thread while keeping previous checkpoints intact."""
    new_thread_id = str(uuid.uuid4())
    choices, _ = _build_thread_choices()
    updated_dropdown = gr.Dropdown(choices=choices, value=None)
    return [], "—", new_thread_id, updated_dropdown


def refresh_pdf_list(dropdown_value=None):
    """Refresh the list of local PDFs for the dropdown."""
    local_pdfs_list = list_local_pdfs()
    return gr.Dropdown(
        label="Available PDFs (local folder)",
        choices=local_pdfs_list,
        value=dropdown_value,
    )


def ingest_pdf(uploaded_pdf_path: str):
    """Copy uploaded PDF to PDF_DIR and index it into the vector store."""
    if not uploaded_pdf_path:
        return (
            gr.Markdown(value="❌ No file received."),
            refresh_pdf_list(),
        )

    filename = os.path.basename(uploaded_pdf_path)
    dest_path = os.path.join(PDF_DIR, filename)

    shutil.copy2(uploaded_pdf_path, dest_path)
    status = vector_store_wrapper.add_document_from_filepath(dest_path)
    status = "✅ PDF saved to local folder!\n\n" + status

    return (
        gr.Markdown(value=status),
        refresh_pdf_list(dropdown_value=filename),
    )


initial_choices, initial_selected = _build_thread_choices()

with gr.Blocks(title="Finsight RAG Chat") as demo:
    gr.Markdown("# Finsight RAG Chat")
    thread_state = gr.State(lambda: str(uuid.uuid4()))

    with gr.Row():
        recent_threads_dd = gr.Dropdown(
            label="Recent chats (last 5)",
            choices=initial_choices,
            value=initial_selected,
            scale=4,
        )
        load_chat_btn = gr.Button("Load Chat", scale=1)

    with gr.Row():
        chatbot = gr.Chatbot(height=520)

        with gr.Column(scale=1):
            gr.Markdown("### Debug")
            with gr.Accordion("Debug info", open=False):
                debug_box = gr.Markdown("—")

            with gr.Accordion("PDF Management", open=False):
                gr.Markdown("### PDF Manager")
                pdf_upload = gr.File(
                    label="Upload a PDF (it will be saved locally + indexed)",
                    file_types=[".pdf"],
                    type="filepath",
                )
                ingest_btn = gr.Button("Add PDF to Vector DB", variant="primary")
                ingest_status = gr.Markdown("—")

            with gr.Accordion("Local PDFs", open=False):
                gr.Markdown("### Local PDFs")
                pdf_dropdown = gr.Dropdown(
                    label="Available PDFs (local folder)",
                    choices=list_local_pdfs(),
                    value=None,
                )
                refresh_btn = gr.Button("Refresh list")
                pdf_file_out = gr.File(label="Selected PDF (download/view)")

    msg = gr.Textbox(
        label="Message",
        placeholder="Ask a question…",
        autofocus=True,
    )
    send = gr.Button("Send", variant="primary")
    clear = gr.Button("Clear")

    load_chat_btn.click(
        load_selected_chat,
        inputs=[recent_threads_dd, thread_state],
        outputs=[chatbot, debug_box, thread_state],
    )

    send.click(
        call_agent,
        inputs=[msg, chatbot, thread_state],
        outputs=[msg, chatbot, debug_box, thread_state, recent_threads_dd],
    )
    msg.submit(
        call_agent,
        inputs=[msg, chatbot, thread_state],
        outputs=[msg, chatbot, debug_box, thread_state, recent_threads_dd],
    )

    clear.click(
        reset_conversation,
        inputs=None,
        outputs=[chatbot, debug_box, thread_state, recent_threads_dd],
    )

    ingest_btn.click(
        ingest_pdf,
        inputs=[pdf_upload],
        outputs=[ingest_status, pdf_dropdown],
    )

    refresh_btn.click(
        refresh_pdf_list,
        inputs=None,
        outputs=[pdf_dropdown],
    )

    pdf_dropdown.change(
        get_pdf_path,
        inputs=[pdf_dropdown],
        outputs=[pdf_file_out],
    )

if __name__ == "__main__":
    try:
        demo.launch(share=False)
    finally:
        agent.shutdown_agent()