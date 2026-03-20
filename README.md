# RAG — Retrieval Augmented Generation

A end-to-end RAG pipeline that transcribes YouTube videos and enables natural language Q&A over the content using OpenAI and Pinecone.

## What it does

1. Downloads a YouTube video and extracts audio using `yt-dlp`
2. Transcribes audio to text using OpenAI Whisper
3. Splits the transcript into chunks and generates embeddings via OpenAI
4. Stores embeddings in-memory (DocArray) or persistently (Pinecone)
5. Answers questions by retrieving relevant chunks and passing them as context to GPT-3.5-turbo

## Architecture

```
YouTube Video
    → yt-dlp (download)
    → Whisper (transcribe)
    → RecursiveCharacterTextSplitter (chunk)
    → OpenAI Embeddings (vectorize)
    → DocArray / Pinecone (store)
    → Similarity Search + GPT-3.5-turbo
    → Answer
```

## Prerequisites

- Python 3.8+
- FFmpeg (required by Whisper for audio processing)
- OpenAI API key
- Pinecone API key (optional, for persistent vector storage)

## Setup

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_API_ENV=your_pinecone_environment
```

## Usage

Launch the notebook and run cells sequentially:

```bash
jupyter notebook rag.ipynb
```

| Section | Description |
|---------|-------------|
| Cells 1–4 | Basic LLM chain setup and prompt templating |
| Cells 5–7 | YouTube download and Whisper transcription |
| Cells 8–11 | Document splitting and embedding |
| Cells 12–14 | In-memory RAG chain (DocArray) |
| Cells 15–17 | Persistent RAG chain (Pinecone) |

Example query:

```python
chain.invoke("What is synthetic intelligence?")
# → 'Synthetic intelligence is described as the next stage of development...'
```

## Dependencies

| Package | Purpose |
|---------|---------|
| `openai` | LLM and embeddings API |
| `langchain` + `langchain-openai` | Chain orchestration |
| `langchain_pinecone` | Pinecone vector store integration |
| `whisper` | Audio-to-text transcription |
| `yt-dlp` | YouTube video/audio download |
| `tiktoken` | Token counting |
| `python-dotenv` | Environment variable loading |
| `scikit-learn` | Cosine similarity utilities |
| `docarray` | In-memory vector store |

## Project Structure

```
RAG/
├── rag.ipynb           # Main notebook with full pipeline
├── transcription.txt   # Pre-generated transcript (Lex Fridman × Andrej Karpathy)
├── requirements.txt    # Python dependencies
└── .env                # API keys (not committed)
```
