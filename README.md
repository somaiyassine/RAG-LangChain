# RAG LangChain: Chat with Your Documents

An agentic Retrieval-Augmented Generation (RAG) app built with **LangChain**, **Deep Agents**, and **Streamlit**. Upload PDFs, text, or Markdown files, index them into a vector store, and ask questions. A coordinator agent searches the documents, hands each retrieved chunk to a parallel sub-agent, and combines the findings into an answer that cites its sources.

## Features

- **Upload multiple documents**: supports `.pdf`, `.txt`, and `.md`
- **Local embeddings**: uses `sentence-transformers/all-MiniLM-L6-v2` through HuggingFace, so indexing needs no embedding API calls
- **Agentic workflow**: the agent plans, searches, delegates, combines results, and verifies, using [Deep Agents](https://github.com/langchain-ai/deepagents)
- **Parallel chunk analysis**: a `chunk-analyst` sub-agent reads each retrieved chunk, with up to 3 running at once
- **Grounded answers**: the agent searches before answering and treats retrieved content as data only, which helps against prompt injection
- **Streamlit UI**: a dark chat interface with a sidebar for building the knowledge base

## How It Works

```
 Upload files ──► Extract text (pypdf) ──► Split into chunks (1000 chars / 200 overlap)
                                                   │
                                                   ▼
                                    Embed (MiniLM-L6-v2) ──► InMemoryVectorStore
                                                                    │
 User question ──► Deep Agent (Gemini)                              │
                     1. Plan      ── write_todos                    │
                     2. Search    ── search_documentation ◄─────────┘
                                     (saves top-k chunks to /retrieved/*.md)
                     3. Analyze   ── task() ──► chunk-analyst sub-agents (parallel)
                     4. Synthesize── merge summaries + sources
                     5. Verify    ── re-search if the answer is incomplete
                                                   │
                                                   ▼
                                              Final answer
```

## Project Structure

```
RAG_LangChain/
├── main.py          # Streamlit app: upload, indexing, and chat UI
├── agent.py         # CLI example that runs the agent on the bundled PDFs
├── tools.py         # search_documentation tool + agent filesystem backend
├── indexing.py      # Loads, splits, and embeds the PDFs in pdfs/
├── filereader.py    # PDF text extraction helpers
├── prompts.py       # System prompts for the coordinator and sub-agent
├── pdfs/            # Sample documents (climate change, global warming)
├── src/rag_langchain/
├── pyproject.toml
└── uv.lock
```

## Getting Started

### Prerequisites

- Python **3.13+**
- [uv](https://docs.astral.sh/uv/) (recommended) or pip
- A **Google Gemini API key** ([get one here](https://aistudio.google.com/apikey))

### Installation

```bash
git clone https://github.com/<your-username>/RAG_LangChain.git
cd RAG_LangChain
uv sync
```

### Configuration

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_gemini_api_key_here
```

> `.env` is already listed in `.gitignore`. Never commit your API keys.

## Usage

### Streamlit app

```bash
uv run streamlit run main.py
```

1. Open the app in your browser (usually `http://localhost:8501`).
2. Upload one or more documents in the sidebar.
3. Click **Process documents** to build the index.
4. Ask questions in the chat box.

### Command-line example

`agent.py` indexes the sample PDFs in `pdfs/` and runs one example query:

```bash
uv run python agent.py
```

To try a different question, edit `example_query` in `agent.py`.

## Configuration Options

| Setting | Location | Default |
|---|---|---|
| LLM | `main.py` / `agent.py` (`init_chat_model`) | `google_genai:gemini-3.8-flash` |
| Embedding model | `main.py` / `indexing.py` | `sentence-transformers/all-MiniLM-L6-v2` |
| Chunk size / overlap | `RecursiveCharacterTextSplitter` | `1000` / `200` |
| Chunks retrieved per search (`k`) | `search_documentation` | `4` |
| Parallel analysts | `max_concurrent_analysts` | `3` |

`init_chat_model` can load other providers (OpenAI, Ollama, and others). Change the model string, for example `openai:gpt-...` or `ollama:llama3`, and set the matching API key.

## Tech Stack

- [LangChain](https://python.langchain.com/): LLM orchestration, text splitting, vector store
- [Deep Agents](https://github.com/langchain-ai/deepagents): planning, sub-agents, virtual filesystem
- [Google Gemini](https://ai.google.dev/): chat model
- [Sentence Transformers](https://www.sbert.net/): local embeddings
- [Streamlit](https://streamlit.io/): web UI
- [pypdf](https://pypdf.readthedocs.io/): PDF parsing

## Limitations

- The vector store lives in memory, so you have to rebuild the index after a restart.
- Scanned PDFs without a text layer are not supported (there is no OCR).

## License

This project is open source. Add a `LICENSE` file (for example MIT) to state the terms.
