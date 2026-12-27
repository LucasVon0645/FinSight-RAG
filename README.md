# FinSight RAG

**FinSight RAG** is a financial analysis assistant that combines Retrieval-Augmented Generation (RAG), agent-based reasoning, and domain-specific sentiment analysis. It can answer questions from indexed financial reports, retrieve mocked company financial data, analyze data in a sandbox, and return generated CSV or chart artifacts.

The project demonstrates:

* **LangGraph** agent orchestration, routing, and persisted conversation checkpoints
* **MCP** integration with a FastMCP server and MCP client
* A **sandbox for LLM-generated code**, where the model can analyze CSV artifacts without receiving their raw data, generating plots, charts, or summaries.
* **Multi-hop RAG** for questions that require multiple retrieval and reasoning steps
* A **fine-tuned Hugging Face model** for financial sentiment classification
* **FastAPI** asynchronous endpoints for chat and conversation history

The current interface is a **Gradio** application backed by the FastAPI service.

Interface localhost link: [Gradio UI](http://localhost:7860)

![Finsight RAG interface](docs/web_interface.png)

---

## 🚀 Project Overview

FinSight RAG enables users to:

* Upload and store financial reports (e.g., annual reports, earnings statements)
* Ask natural language questions about the content
* Retrieve relevant document chunks using vector search
* Generate grounded answers using LLMs
* Perform **financial sentiment analysis** on extracted statements
* Interact with the system via a **Gradio-based UI**

The project combines **RAG pipelines**, **agent-based reasoning**, and **fine-tuned financial NLP models** for robust financial analysis.

---

## 🔨 Main Tools

* LangGraph – Agent orchestration  
* LangChain – Retrieval-Augmented Generation (RAG)  
* Hugging Face Transformers – Financial sentiment classification  
* FastMCP – MCP server and financial data tools
* FastAPI – Asynchronous backend endpoints
* Gradio – Web-based user interface

## 🧠 Core Features

* **Retrieval-Augmented Generation (RAG)**

  * Semantic document retrieval using embeddings
  * Context-aware answer generation
* **Financial Sentiment Analysis**

  * Fine-tuned DistilBERT model on financial text
* **Agent-Based Reasoning**

  * Multi-hop RAG using LangGraph agents

* **Interactive UI**

  * Gradio-powered web interface with chat history
  * Expandable sources below RAG responses
  * Debug panel with route and routing reason

## 🔄 How It Works

The application provides a Gradio chat interface for asking questions about indexed financial reports. The side panel contains additional debug information, including the route selected by the agent and, for multi-hop questions, the hops, subquestions, and notes produced during the process.

The LangGraph agent is implemented in [`finsight_rag/agent/agent.py`](finsight_rag/agent/agent.py). It supports five main routes:

* **Single-hop RAG** – retrieves relevant document chunks and generates an answer.
* **General** – answers conceptual questions without document retrieval.
* **Plan multi-hop RAG** – handles questions that require several retrieval steps.
* **Clarify** – asks for more information when the question cannot be resolved.
* **MCP tools** – retrieves mocked company data, runs sentiment analysis, or exports a CSV for sandbox analysis.

In the multi-hop flow, the agent repeatedly plans the next subquestion, retrieves evidence, writes notes from the retrieved documents, and decides whether to continue. Once enough evidence is available, it summarizes the notes into a final answer.

![Basic agent flow](docs/agent_basic_arch.png)

Chat models are tested with Google GenAI and Hugging Face, both accessed through LangChain wrappers. Their construction and configuration are defined in [`finsight_rag/llms/llm_service.py`](finsight_rag/llms/llm_service.py).

The last three user/assistant turns are passed to the chat model, while the retrieved document chunks are provided as additional context. The agent can also call the sentiment analysis model on extracted statements to classify their financial tone.

The RAG service uses **LangChain** for document retrieval and answer generation, with **Chroma** as the persistent vector database. Documents are embedded, stored as searchable chunks, retrieved for each question, and passed to the selected chat model as context.

The application keeps the latest three user/assistant turns as conversational context. Source content is displayed in the interface but is not included in that chat history.

---

## 🧩 MCP Server and Financial Data Tools

The project includes a basic MCP server built with **FastMCP** in [`finsight_rag/mcp/server.py`](finsight_rag/mcp/server.py). The server exposes tools for:

* `get_company_financials` – retrieve one company's financial metrics for one quarter or all available periods
* `compare_companies` – compare companies for one reporting period
* `batch_sentiment_analysis` – classify custom texts or stored company excerpts with the fine-tuned sentiment model
* `export_financials_csv` – export available company periods to a CSV artifact for analysis

The company and excerpt data is fictional and mocked in [`data/mcp/sample_financials.json`](data/mcp/sample_financials.json). The MCP client in [`finsight_rag/mcp/client.py`](finsight_rag/mcp/client.py) connects the LangGraph agent to the MCP server, converts MCP tools into LangChain tools, and lets the agent choose the appropriate tool for each request.

## 💾 LangGraph Checkpoints and Conversation History

The agent uses a LangGraph SQLite checkpointer to preserve state between requests. Each chat uses a `thread_id`, and LangGraph writes checkpoint snapshots for that thread to:

```text
data/agent/checkpoints/finsight_checkpoints.sqlite
```

This allows the agent to retain prior messages and state across separate chats or application restarts. The FastAPI `/chats` endpoint reads recent checkpoint threads, while `/chats/{chat_id}/messages` reconstructs the user and assistant messages for a selected thread.

## 🧪 Sandbox Analysis and Artifact References

The agent can use the MCP server to export a CSV artifact and then call a local `run_code` tool. The local sandbox is implemented in [`finsight_rag/sandbox/local_sandbox.py`](finsight_rag/sandbox/local_sandbox.py):

* Copies the selected CSV into an isolated run directory
* Executes LLM-generated Python with `-I` and a 15-second timeout
* Uses a non-interactive Matplotlib backend for chart generation
* Captures `stdout` and `stderr`
* Copies generated files into a new artifact directory

The model does **not** receive the raw CSV contents or base64-encoded files in its context. The MCP export response provides a CSV schema and row count, and the sandbox returns only execution output plus references to generated artifacts. This keeps the context window focused while still allowing pandas and plotting code to analyze the data.

Artifacts are passed by reference through the API as:

```json
{
  "artifact_id": "uuid",
  "filename": "chart.png",
  "url": "uuid/chart.png"
}
```

The Gradio frontend resolves these references under the local `artifacts/` directory, displays images, and exposes files for download. The raw artifact data is not embedded in the LLM prompt.

## ⚡ FastAPI Backend

The asynchronous FastAPI backend is defined in [`finsight_rag/api/main.py`](finsight_rag/api/main.py). It initializes one shared LangGraph application and SQLite checkpointer for the application lifetime and uses per-chat locks to serialize concurrent requests for the same thread.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Returns `{"status": "ok"}` for a basic service-health check |
| `POST` | `/chat` | Sends a query to the agent; optionally accepts a `chat_id`, creates a new thread when omitted, and returns the answer, debug information, sources, and artifact references |
| `GET` | `/chats` | Lists recent chat threads and their labels; supports `limit` from 1 to 50 |
| `GET` | `/chats/{chat_id}/messages` | Returns the persisted user and assistant messages for a selected chat thread |

The `/chat` response includes `artifacts`, where each item is a reference (`artifact_id`, `filename`, and `url`) rather than raw file content or a base64 string.

![FastAPI Swagger documentation](docs/swagger-docs-print.png)

---

## 🏗️ Project Structure

```text
root/
├── .venv/                # Virtual environment
├── .vscode/              # VS Code configuration
├── data/                 # Documents and datasets
├── models/               # Saved and fine-tuned models
├── docs/                 # Architecture and interface images
├── artifacts/            # Generated artifacts (charts, CSVs, etc.)
├── sandbox_runs/         # Local sandbox execution runs, including the python code generated by the LLM
├── finsight_rag/         # Core application package
│   ├── agent/            # LangGraph agent logic
│   ├── api/              # FastAPI endpoints and request/response models
│   ├── artifacts/        # Artifact reference and storage service
│   ├── config/           # Configuration files
│   ├── datasets/         # Dataset download scripts
│   ├── ingest/           # Document ingestion
│   ├── llms/             # Functions returning LLM instances
│   ├── logging_config.py  # Loguru console and file logging
│   ├── mcp/              # FastMCP server and MCP client
│   ├── rag/              # RAG pipelines and retrievers
│   ├── sandbox/          # Local code execution sandbox
│   ├── sentiment/        # Sentiment analysis module
│   ├── train/            # Model training scripts
│   ├── app.py            # Application entry point
│   ├── utils.py          # Shared utilities
│   └── tests/            # Unit and integration tests
├── pyproject.toml        # Project dependencies
├── poetry.lock           # Locked dependency versions
└── .gitignore
```

---

## 🧪 Models & Technologies

### 🔍 Embeddings

* **sentence-transformers/all-MiniLM-L6-v2**

Used for:

* Semantic document chunking
* Vector-based retrieval

---

### 📈 Sentiment Analysis Model

* **distilbert-base-uncased**
* Fine-tuned on **Financial PhraseBank**

Purpose:

* Classify sentiment in financial statements
* Capture domain-specific financial tone (positive, neutral, negative)

---

### 💬 Language Models (Chat Models)

The configured chat model is selected in `finsight_rag/config/chat_llm_config.yaml`. The project has been tested with:

* **Google GenAI** models such as **gemini-2.5-flash**
* **Hugging Face** chat models

Used for:

* Answer generation
* Multi-step reasoning
* Agent decision-making
* Tool Calls (e.g., MCP tools, sentiment analysis, sandbox code execution) 

---

### 🧠 AI Agents

* **LangGraph**

  * Orchestrates reasoning steps
  * Coordinates RAG retrieval + tool calls
  * Enables structured, explainable workflows

---

### 🔗 RAG Framework

* **LangChain**

  * Document loaders
  * Chunking & indexing
  * Retrieval pipelines

---

### 🖥️ User Interface

* **Gradio**

  * Simple and interactive UI
  * Chat-style financial analysis interface
  * Expandable source details for retrieved documents

### 📝 Logging

The application uses **Loguru** for console and rotating file logs. Logs include model configuration, agent nodes, route decisions, multi-hop progress, and RAG timings. The default log file is `logs/finsight.log`.

Set a more detailed log level in PowerShell with:

```powershell
$env:FINSIGHT_LOG_LEVEL = "DEBUG"
```

---

## ⚙️ Installation

```bash
git clone https://github.com/your-username/finsight-rag.git
cd finsight-rag
poetry config virtualenvs.in-project true
poetry install
```

---

## ▶️ Running the Application

Run the Gradio UI with:

```bash
poetry run python -m finsight_rag.app
```

Access the UI at `http://localhost:7860`.

Run the FastAPI backend service with:

```bash
poetry run uvicorn finsight_rag.api.main:app --host 127.0.0.1 --port 8000 --reload
```

Run the MCP server with:

```bash
poetry run python -m finsight_rag.mcp.server
```

---

## 🧪 Training the Sentiment Model

```bash
poetry run python finsight_rag/train/train_sentiment_analyser.py
```

---

## 📚 References

* Financial PhraseBank Dataset
* Hugging Face Transformers
* LangChain
* LangGraph
* Sentence Transformers

---

## 💡 Examples

### 1. Generate a plot

This request compares the revenue of SAP, Siemens, and BMW for the last quarter of 2024. The agent exports the requested data, runs plotting code in the local sandbox, and returns the generated chart as an artifact.

> Create for me a plot comparing the revenue of the last quarter of 2024 for the following companies: SAP, Siemens and BMW. Give me a concise answer.

![Plot generation example](docs/example-asking-for-plot.png)

### 2. Generate a CSV with analysis

This follow-up query uses the conversation context to infer that the requested companies are SAP, Siemens, and BMW. The agent generates a CSV containing the requested metrics and returns it as an artifact.

> Now give me in a CSV file for these companies the following metrics:
>
> Average revenue over the quarters, quarter with highest revenue, and average debt to EBITDA over the quarters.
>
> For each company, include the ticker, name of the company, and sector.

![CSV analysis example](docs/example-asking-for-csv-metrics.png)

### 3. Sentiment analysis

The MCP sentiment tool evaluates the financial excerpts for a company with the fine-tuned Hugging Face model and returns a per-excerpt breakdown and overall sentiment.

> Evaluate the sentiment of the excerpts of SAP SE.

![Sentiment analysis example](docs/sentiment-analysis-example.png)

### 4. Multi-hop RAG

This example requires the agent to retrieve and combine evidence from multiple reports before answering the comparison question.

> Compare the number of aircraft sold by Embraer and by Airbus according to the reports.

![Multi-hop RAG example](docs/example-multiop-rag.png)

---

## 📄 License

This project is licensed under the **MIT License**.

---
