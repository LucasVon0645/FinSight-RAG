from html import escape
import os
import shutil
import uuid

from pathlib import Path
import pandas as pd

import gradio as gr
import httpx

from finsight_rag.logging_config import configure_logging, logger
from finsight_rag.utils import get_local_pdfs_dir, get_pdf_path, list_local_pdfs, resolve_project_path

configure_logging()

API_BASE_URL = os.getenv("FINSIGHT_API_URL", "http://127.0.0.1:8000")
PDF_DIR = get_local_pdfs_dir()

CHAT_TIMEOUT = httpx.Timeout(connect=10.0, read=120.0, write=10.0, pool=10.0)
READ_TIMEOUT = httpx.Timeout(connect=5.0, read=15.0, write=5.0, pool=5.0)

ARTIFACTS_ROOT = Path(resolve_project_path("artifacts")).resolve()
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}

def split_artifacts(artifacts: list[dict] | None) -> tuple[list[str], list[str], pd.DataFrame | None]:
    """Split artifacts into images, files, and a preview of the first CSV if present."""
    images, files, df_preview = [], [], None
    for art in artifacts or []:
        rel = (art.get("url") or f"{art.get('artifact_id', '')}/{art.get('filename', '')}").lstrip("/")
        path = (ARTIFACTS_ROOT / rel).resolve()
        if not path.is_relative_to(ARTIFACTS_ROOT) or not path.is_file():
            continue
        p = str(path)
        files.append(p)
        if path.suffix.lower() in IMAGE_EXTS:
            images.append(p)
        elif df_preview is None and path.suffix.lower() == ".csv":
            df_preview = pd.read_csv(path).head(20)
    return images, files, df_preview


def render_assistant_message(answer: str, sources: str = "") -> str:
    """Render an assistant answer with optional collapsible sources."""
    answer_html = escape(answer or "").replace("\n", "<br>")
    if not sources:
        return answer_html

    sources_html = escape(sources).replace("\n", "<br>")
    return (
        f'<div class="finsight-answer">{answer_html}</div>'
        '<details class="finsight-sources">'
        "<summary>Sources</summary>"
        f'<div class="finsight-source-content">{sources_html}</div>'
        "</details>"
    )


def format_debug_markdown(chat_id: str, debug: dict | None) -> str:
    """Format debug metadata returned by the API for the sidebar."""
    lines: list[str] = []
    if chat_id:
        lines.append(f"**chat_id:** `{chat_id}`")

    meta = debug or {}
    route_mode = meta.get("route_mode")
    if route_mode:
        lines.append(f"**route_mode:** `{route_mode}`")
    if meta.get("route_reasoning"):
        lines.append(f"**route_reasoning:** {meta['route_reasoning']}")

    if route_mode == "multihop_rag":
        hop = meta.get("hop")
        notes = meta.get("notes", [])
        subquestions = meta.get("subquestions", [])
        reasonings = meta.get("reasonings", [])
        if hop is not None:
            lines.append(f"**hop:** {hop}")
        if reasonings:
            lines.append("**planning_reasonings:**\n" + "\n".join(f"- {r}" for r in reasonings))
        if subquestions:
            lines.append("**subquestions:**\n" + "\n".join(f"- {s}" for s in subquestions))
        if notes:
            lines.append("**notes:**\n" + "\n".join(f"{n}" for n in notes))

    return "\n\n".join(lines) if lines else "—"


async def _build_chat_choices(limit: int = 5) -> tuple[list[tuple[str, str]], str | None]:
    """Fetch recent (label, chat_id) choices from GET /chats."""
    try:
        async with httpx.AsyncClient(base_url=API_BASE_URL, timeout=READ_TIMEOUT) as client:
            resp = await client.get("/chats", params={"limit": limit})
            resp.raise_for_status()
            payload = resp.json()
    except httpx.HTTPError as exc:
        logger.warning("Failed to fetch chat list from API: {}", exc)
        return [], None

    chats = payload.get("chats", [])
    choices = [(item["label"], item["chat_id"]) for item in chats]
    default_id = payload.get("default_chat_id") or (choices[0][1] if choices else None)
    return choices, default_id


async def init_ui_state():
    """Populate the recent chats dropdown once the UI session loads."""
    choices, default_id = await _build_chat_choices(limit=5)
    return gr.Dropdown(choices=choices, value=default_id)


async def load_selected_chat(selected_chat_id: str | None, current_chat_id: str):
    """Load persisted messages for a chat_id via GET /chats/{chat_id}/messages."""
    if not selected_chat_id:
        return gr.update(), "—", current_chat_id

    try:
        async with httpx.AsyncClient(base_url=API_BASE_URL, timeout=READ_TIMEOUT) as client:
            resp = await client.get(f"/chats/{selected_chat_id}/messages")
            if resp.status_code == 404:
                return [], f"**chat_id:** `{selected_chat_id}`\n\nEmpty conversation.", selected_chat_id
            resp.raise_for_status()
            payload = resp.json()
    except httpx.HTTPError as exc:
        logger.error("Failed to load messages for chat_id={}: {}", selected_chat_id, exc)
        return gr.update(), f"**chat_id:** `{selected_chat_id}`\n\nFailed to load messages.", current_chat_id

    ui_history = []
    for msg in payload.get("messages", []):
        role = msg.get("role")
        content = msg.get("content") or ""
        if not content:
            continue
        if role == "user":
            ui_history.append({"role": "user", "content": content})
        elif role == "assistant":
            ui_history.append({"role": "assistant", "content": render_assistant_message(content)})

    debug_text = f"**chat_id:** `{selected_chat_id}`\n\nResumed persisted conversation."
    return ui_history, debug_text, selected_chat_id


async def call_agent_api(message: str, history: list[dict] | None, chat_id: str):
    """Send a user turn to POST /chat and update the UI state."""
    history = history or []
    clean_message = (message or "").strip()
    if not clean_message:
        return "", history, "—", chat_id, gr.update()

    logger.info("UI request started chat_id={} question={}", chat_id, clean_message[:120])

    try:
        async with httpx.AsyncClient(base_url=API_BASE_URL, timeout=CHAT_TIMEOUT) as client:
            resp = await client.post(
                "/chat",
                json={"query": clean_message, "chat_id": chat_id},
            )
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPError as exc:
        logger.error("Chat API request failed chat_id={}: {}", chat_id, exc)
        error_history = history + [
            {"role": "user", "content": clean_message},
            {"role": "assistant", "content": escape(f"Request failed: {exc}")},
        ]
        return "", error_history, f"**chat_id:** `{chat_id}`\n\nAPI error.", chat_id, gr.update()

    answer = data.get("answer", "")
    sources = data.get("sources", "")
    debug_data = data.get("debug") or {}
    debug_text = format_debug_markdown(chat_id, debug_data)

    choices, _ = await _build_chat_choices(limit=5)
    updated_dropdown = gr.Dropdown(choices=choices, value=chat_id)

    logger.info(
        "UI request completed chat_id={} route_mode={}",
        chat_id,
        debug_data.get("route_mode", "unknown"),
    )
    
    
    images, files, df_preview = split_artifacts(data.get("artifacts"))
    img_msgs = [{"role": "assistant", "content": gr.Image(img)} for img in images]
    updated_history = history + [
        {"role": "user", "content": clean_message},
        {"role": "assistant", "content": render_assistant_message(answer, sources)},
        *img_msgs,
    ]
    return "", updated_history, debug_text, chat_id, updated_dropdown, files or None, df_preview

async def reset_conversation():
    """Start a new chat session while keeping previous checkpoints intact."""
    new_chat_id = str(uuid.uuid4())
    choices, _ = await _build_chat_choices(limit=5)
    updated_dropdown = gr.Dropdown(choices=choices, value=None)
    return [], "—", new_chat_id, updated_dropdown, None, None


def refresh_pdf_list(dropdown_value=None):
    """Refresh the list of local PDFs for the dropdown."""
    local_pdfs_list = list_local_pdfs()
    return gr.Dropdown(
        label="Available PDFs (local folder)",
        choices=local_pdfs_list,
        value=dropdown_value,
    )


def ingest_pdf(uploaded_pdf_path: str):
    """Copy an uploaded PDF into PDF_DIR and report ingestion status."""
    if not uploaded_pdf_path:
        return gr.Markdown(value="No file received."), refresh_pdf_list()

    filename = os.path.basename(uploaded_pdf_path)
    dest_path = os.path.join(PDF_DIR, filename)
    shutil.copy2(uploaded_pdf_path, dest_path)

    # Defer vector-store indexing to a dedicated API endpoint when available.
    status = f"PDF saved to local folder: `{filename}`"
    return gr.Markdown(value=status), refresh_pdf_list(dropdown_value=filename)


with gr.Blocks(title="FinSight RAG Chat") as finsight_app:
    gr.Markdown("# FinSight RAG Chat")
    chat_state = gr.State(lambda: str(uuid.uuid4()))

    with gr.Row():
        recent_chats_dd = gr.Dropdown(
            label="Recent chats (last 5)",
            choices=[],
            value=None,
            scale=4,
        )
        load_chat_btn = gr.Button("Load Chat", scale=1)

    with gr.Row():
        chatbot = gr.Chatbot(height=520)

        with gr.Column(scale=1):
            gr.Markdown("### Debug")
            with gr.Accordion("Debug info", open=False):
                debug_box = gr.Markdown("—")

            with gr.Accordion("Artifacts", open=True):
                artifact_files_out = gr.File(label="Artifacts", file_count="multiple")
                csv_preview_df = gr.Dataframe(label="CSV preview", interactive=False)

            with gr.Accordion("PDF Management", open=False):
                gr.Markdown("### PDF Manager")
                pdf_upload = gr.File(
                    label="Upload a PDF (saved locally)",
                    file_types=[".pdf"],
                    type="filepath",
                )
                ingest_btn = gr.Button("Save PDF Locally", variant="primary")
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

    finsight_app.load(
        init_ui_state,
        inputs=None,
        outputs=[recent_chats_dd],
    )

    load_chat_btn.click(
        load_selected_chat,
        inputs=[recent_chats_dd, chat_state],
        outputs=[chatbot, debug_box, chat_state],
    )

    chat_outputs = [
        msg,
        chatbot,
        debug_box,
        chat_state,
        recent_chats_dd,
        artifact_files_out,
        csv_preview_df,
    ]
    send.click(call_agent_api, inputs=[msg, chatbot, chat_state], outputs=chat_outputs)
    msg.submit(call_agent_api, inputs=[msg, chatbot, chat_state], outputs=chat_outputs)

    clear.click(
        reset_conversation,
        inputs=None,
        outputs=[
            chatbot,
            debug_box,
            chat_state,
            recent_chats_dd,
            artifact_files_out,
            csv_preview_df,
        ],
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
    finsight_app.launch(share=False, allowed_paths=[str(ARTIFACTS_ROOT)])