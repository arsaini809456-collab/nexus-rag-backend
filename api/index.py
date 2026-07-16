import os
import traceback

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from pinecone import Pinecone
from groq import Groq

app = FastAPI(title="Study RAG API")


class AskRequest(BaseModel):
    question: str


@app.get("/")
def root():
    return {"status": "API is running"}


@app.post("/ask")
def ask(req: AskRequest):
    try:
        user_question = req.question.strip()
        if not user_question:
            raise ValueError("question must be a non-empty string")

        PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
        if not PINECONE_API_KEY:
            raise RuntimeError("Missing required environment variable: PINECONE_API_KEY")

        pc = Pinecone(api_key=PINECONE_API_KEY)
        index = pc.Index("study-rag")

        embed_response = pc.inference.embed(
            model="multilingual-e5-large",
            inputs=[user_question],
            parameters={"input_type": "query"},
        )
        query_vector = embed_response[0].values

        query_response = index.query(
            vector=query_vector,
            top_k=4,
            include_metadata=True,
        )

        # Extract matches safely
        if isinstance(query_response, dict):
            matches = query_response.get("matches", []) or []
        else:
            matches = getattr(query_response, "matches", []) or []

        contexts = []
        sources = []
        seen_sources = set()

        for m in matches:
            meta = {}
            if isinstance(m, dict):
                meta = m.get("metadata") or {}
            else:
                meta = getattr(m, "metadata", None) or {}

            # context text from common metadata keys
            ctx_text = None
            for k in ("text", "chunk", "content", "document", "source_text"):
                v = meta.get(k)
                if isinstance(v, str) and v.strip():
                    ctx_text = v.strip()
                    break

            if ctx_text:
                contexts.append(ctx_text)

            # source from common metadata keys
            source = None
            for k in ("source", "source_text", "source_title", "document", "doc", "id", "url"):
                v = meta.get(k)
                if isinstance(v, str) and v.strip():
                    source = v.strip()
                    break

            if source and source not in seen_sources:
                seen_sources.add(source)
                sources.append(source)

        context_block = "\n\n".join(contexts) if contexts else ""

       prompt = (
    "You are NEXUS, an expert C++ and Python tutor. "
    "Answer the user question using the provided context. "
    "Follow these rules strictly:\n"
    "1. Answer in simple Hinglish (Hindi + English mix)\n"
    "2. Give clear, accurate technical explanation\n"
    "3. Always include a simple code example in C++\n"
    "4. Use simple language a student can understand\n"
    "5. If context is insufficient, use your own knowledge\n"
    "6. Keep answer concise - max 5-6 lines\n\n"
    f"Context from lectures:\n{context_block}\n\n"
    f"Question: {user_question}\n\n"
    "Answer:"
)

        GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
        if not GROQ_API_KEY:
            raise RuntimeError("Missing required environment variable: GROQ_API_KEY")

        groq_client = Groq(api_key=GROQ_API_KEY)
        llm_response = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
        )
        answer_text = llm_response.choices[0].message.content

        return {"answer": answer_text, "sources": sources}

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "error": str(e),
                "traceback": traceback.format_exc(),
            },
        )

