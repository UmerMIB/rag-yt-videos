import os
import tempfile

from dotenv import load_dotenv
from langchain.prompts import ChatPromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import DocArrayInMemorySearch
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai.chat_models import ChatOpenAI
from langchain_openai.embeddings import OpenAIEmbeddings

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
YOUTUBE_VIDEO = "https://www.youtube.com/watch?v=cdiD-9MMpb0"
TRANSCRIPTION_FILE = "transcription.txt"
PINECONE_INDEX_NAME = "youtube-rag-index"

PROMPT_TEMPLATE = """
Answer the question based on the context below. If you can't
answer the question, reply "I don't know".

Context: {context}

Question: {question}
"""


def transcribe_youtube_video(url: str, output_file: str) -> None:
    """Download a YouTube video, extract audio, and transcribe it with Whisper."""
    import whisper
    from yt_dlp import YoutubeDL

    with tempfile.TemporaryDirectory() as tmpdir:
        ydl_opts = {
            "format": "bestaudio/best",
            "postprocessors": [
                {
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "mp3",
                    "preferredquality": "192",
                }
            ],
            "outtmpl": os.path.join(tmpdir, "%(title)s"),
        }

        with YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            audio_file = ydl.prepare_filename(info).replace(".webm", ".mp3")

        whisper_model = whisper.load_model("base")
        transcription = whisper_model.transcribe(audio_file, fp16=False)["text"].strip()

    with open(output_file, "w") as f:
        f.write(transcription)

    print(f"Transcription saved to {output_file}")


def load_and_split(file_path: str, chunk_size: int = 1000, chunk_overlap: int = 20):
    """Load a text file and split it into chunks."""
    loader = TextLoader(file_path)
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    return splitter.split_documents(documents)


def build_chain(retriever, model, prompt):
    """Build a RAG chain: retrieve context → prompt → model → parse."""
    return (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | model
        | StrOutputParser()
    )


def build_pinecone_chain(documents, embeddings, model, prompt):
    """Build a RAG chain backed by Pinecone (requires PINECONE_API_KEY)."""
    from langchain_pinecone import PineconeVectorStore

    vectorstore = PineconeVectorStore.from_documents(
        documents, embeddings, index_name=PINECONE_INDEX_NAME
    )
    return build_chain(vectorstore.as_retriever(), model, prompt)


def main():
    # --- Transcription ---
    if not os.path.exists(TRANSCRIPTION_FILE):
        print("Transcription not found. Downloading and transcribing video...")
        transcribe_youtube_video(YOUTUBE_VIDEO, TRANSCRIPTION_FILE)

    # --- Document processing ---
    documents = load_and_split(TRANSCRIPTION_FILE)
    print(f"Loaded {len(documents)} document chunks")

    # --- Model & embeddings ---
    model = ChatOpenAI(openai_api_key=OPENAI_API_KEY, model="gpt-3.5-turbo")
    embeddings = OpenAIEmbeddings()
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

    # --- In-memory vector store (DocArray) ---
    # from_documents() internally does the following:
    #   1. extracts raw text from each document chunk
    #      texts = [doc.page_content for doc in documents]
    #   2. calls embeddings.embed_documents(texts)
    #      → sends texts to OpenAI's text-embedding-ada-002 API
    #      → returns a list of float vectors (each 1536-dimensional)
    #   3. stores (text, vector) pairs in RAM
    # You could do this manually:
    #   texts = [doc.page_content for doc in documents]
    #   vectors = embeddings.embed_documents(texts)   # actual API call
    #   vectorstore = DocArrayInMemorySearch.from_texts(texts, embeddings)

    # documents (chunks)
    # └─► from_documents(documents, embeddings)
    #         └─► embeddings.embed_documents(texts)  ← hidden API call
    #                 └─► OpenAI API returns vectors
    #                         └─► stored in RAM as vectorstore

    vectorstore = DocArrayInMemorySearch.from_documents(documents, embeddings)
    print(f"vectorstore {vectorstore.as_retriever()}")
    chain = build_chain(vectorstore.as_retriever(), model, prompt)

    questions = [
        "What is synthetic intelligence?",
        "What is Hollywood going to start doing?",
        "What does Andrej think about physics exploits?",
    ]

    print("\n--- In-memory RAG (DocArray) ---")
    for q in questions:
        print(f"\nQ: {q}")
        print(f"A: {chain.invoke(q)}")

    # --- Pinecone (optional) ---
    if PINECONE_API_KEY:
        print("\n--- Persistent RAG (Pinecone) ---")
        pinecone_chain = build_pinecone_chain(documents, embeddings, model, prompt)
        for q in questions:
            print(f"\nQ: {q}")
            print(f"A: {pinecone_chain.invoke(q)}")
    else:
        print("\nPINCONE_API_KEY not set — skipping Pinecone demo.")


if __name__ == "__main__":
    main()
