import os
from typing import List, Optional

from dotenv import load_dotenv

load_dotenv()


from fastapi import FastAPI

from pydantic import BaseModel

# Google GenAI SDK
from google.genai import Client as GenAIClient

# Pinecone
from pinecone import Pinecone

app = FastAPI(title="Study RAG API")

PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

PINECONE_INDEX_NAME = "study-rag"
EMBEDDING_MODEL = "multilingual-e5-large"
GENERATION_MODEL = "gemini-1.5-flash"

_TOP_K = 4


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answer: str
    matches: List[str]


def _require_env(name: str, value: Optional[str]) -> str:
    if not value:
        raise RuntimeError(
            f"Missing required environment variable: {name}. "
            "Set it in Vercel Environment Variables."
        )
    return value


def get_pinecone_index():
    api_key = _require_env("PINECONE_API_KEY", PINECONE_API_KEY)
    pc = Pinecone(api_key=api_key)
    index = pc.Index(PINECONE_INDEX_NAME)
    return index


def get_genai_client():
    api_key = _require_env("GEMINI_API_KEY", GEMINI_API_KEY)
    return GenAIClient(api_key=api_key)


def create_embedding(client: GenAIClient, text: str) -> List[float]:
    # google-genai embedding call
    # Using the SDK's expected request/response format.
    emb = client.models.embed(
        model=EMBEDDING_MODEL,
        content=text,
    )
    # emb.values is typically a list of floats for the embedding vector.
    return emb.values


def extract_context(matches: List[dict]) -> List[str]:
    contexts: List[str] = []
    for m in matches:
        meta = m.get("metadata") or {}
        # Try common metadata fields. Adjust if your pipeline stores differently.
        for key in ("text", "chunk", "content", "document", "source_text"):
            if key in meta and isinstance(meta[key], str):
                contexts.append(meta[key])
                break
        else:
            # Fallback: if no known metadata field exists, try stringifying metadata.
            if meta:
                contexts.append(str(meta))
    return contexts


@app.get("/")
def status():
    return {
        "status": "ok",
        "message": "Study RAG API is running. Use POST /ask with {\"question\": \"...\"}.",
        "pinecone_index": PINECONE_INDEX_NAME,
        "embedding_model": EMBEDDING_MODEL,
        "generation_model": GENERATION_MODEL,
    }


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    question = req.question.strip()
    if not question:
        raise RuntimeError("Question must be a non-empty string.")

    genai = get_genai_client()
    pinecone_index = get_pinecone_index()

    # 1) Create embedding
    vector = create_embedding(genai, question)

    # 2) Query Pinecone
    # Pinecone python SDK returns matches with metadata.
    query_response = pinecone_index.query(
        vector=vector,
        top_k=_TOP_K,
        include_metadata=True,
    )

    matches = []
    # The SDK may return different shapes; handle typical ones.
    if isinstance(query_response, dict):
        matches = query_response.get("matches", []) or []
    else:
        matches = getattr(query_response, "matches", []) or []

    contexts = extract_context(matches)
    # Combine contexts for prompt
    context_block = "\n\n".join(contexts) if contexts else ""

    # 3) Generate answer in Hinglish using context
    prompt = (
        "You are a helpful study assistant. "
        "Answer the user's question using ONLY the provided context. "
        "If the context is insufficient, say that you don't have enough information. "
        "Respond in Hinglish (Hindi-English mix).\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n\n"
        "Answer (Hinglish):"
    )

    result = genai.models.generate(
        model=GENERATION_MODEL,
        prompt=prompt,
    )

    # result.text is the common field; fall back to string.
    answer = getattr(result, "text", None) or getattr(result, "output", None) or str(result)

    return AskResponse(answer=answer.strip(), matches=contexts)

