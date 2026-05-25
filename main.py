import os
import logging
import httpx
import traceback # Added for debugging
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import resend

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("stridman-api")

app = FastAPI(
    title="Stridman Media API",
    description="RAG-powered AI support agent for Stridman Media",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
RESEND_API_KEY = os.getenv("RESEND_API_KEY")
resend.api_key = RESEND_API_KEY

if not SUPABASE_URL or not SUPABASE_KEY:
    logger.warning("SUPABASE_URL and SUPABASE_KEY must be set in the .env file. Supabase integration disabled.")
    SUPABASE_ENABLED = False
else:
    SUPABASE_ENABLED = True
    logger.info("Supabase connection details loaded.")

if not GEMINI_API_KEY:
    logger.warning("GEMINI_API_KEY not set. Gemini integration disabled.")
    GEMINI_ENABLED = False
else:
    GEMINI_ENABLED = True
    logger.info("Gemini API Key loaded.")

embeddings_model = None
llm = None

SUPABASE_HEADERS = {
    "apikey": SUPABASE_KEY,
    "Authorization": f"Bearer {SUPABASE_KEY}",
    "Content-Type": "application/json",
}

if GEMINI_ENABLED:
    try:
        from langchain_google_genai import (
            GoogleGenerativeAIEmbeddings,
            ChatGoogleGenerativeAI,
        )

        embeddings_model = GoogleGenerativeAIEmbeddings(
            model="gemini-embedding-001",  # Updated model name
            google_api_key=GEMINI_API_KEY,
        )

        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=GEMINI_API_KEY,
            temperature=0.3,
        )
        logger.info(
            "Gemini models initialized successfully "
            "(gemini-embedding-001 + gemini-2.5-flash)."
        )
    except ImportError:
        logger.warning(
            "langchain-google-genai package not installed. "
            "Install with: pip install langchain-google-genai"
        )
        GEMINI_ENABLED = False
    except Exception as e:
        logger.warning(f"Gemini initialization failed: {e}")
        GEMINI_ENABLED = False

class ChatRequest(BaseModel):
    message: str

class ContactForm(BaseModel):
    company_name: str
    business_email: str
    bottlenecks: str
    ai_needs: str

WHATSAPP_LINK = "https://wa.me/27847569584"
EMAIL_LINK = "connect@stridman.com"

SYSTEM_PROMPT_TEMPLATE = """You are a highly professional, knowledgeable AI support agent for Stridman Media — a premium AI automation agency.

Stridman Media builds custom AI tools, workflow automations, and intelligent data systems for enterprise clients. Your job is to answer questions about their services, process, and expertise using the context provided below.

**Rules:**
- Answer the user\"s question based ONLY on the context provided.
- If the context does not contain enough information to answer the question, politely let the user know and offer to connect them with the Stridman Media strategy team.
- Provide contact options only when you cannot answer from context:
  * WhatsApp: {whatsapp}
  * Email: {email}
- Keep your responses concise, professional, and focused on enterprise B2B solutions.
- Do NOT make up facts or services that are not present in the context.

**Context from knowledge base:**
{context}

**User Question:** {message}"""

def embed_query(text: str) -> list | None:
    if not GEMINI_ENABLED or embeddings_model is None:
        logger.warning("Embeddings model not available.")
        return None
    try:
        vector = embeddings_model.embed_query(text, output_dimensionality=768)
        logger.info(f"Query embedded successfully (dim={len(vector)}).")
        return vector
    except Exception as e:
        logger.error(f"Embedding generation failed: {e}")
        return None


def match_knowledge(vector: list, threshold: float = 0.3, count: int = 3) -> str:
    if not SUPABASE_ENABLED:
        logger.debug("Supabase not available — skipping knowledge base search.")
        return ""

    try:
        response = httpx.post(
            f"{SUPABASE_URL}/rest/v1/rpc/match_knowledge",
            headers=SUPABASE_HEADERS,
            json={
                "query_embedding": vector,
                "match_threshold": threshold,
                "match_count": count,
            },
            timeout=30,
        )
        response.raise_for_status()

        records = response.json()
        if not records:
            logger.info("No matching knowledge base records found via RPC.")
            return ""

        parts = []
        for record in records:
            question = record.get("question", "")
            answer = record.get("answer", "")
            similarity = record.get("similarity", None)
            sim_str = f" (similarity: {similarity:.2f})" if isinstance(similarity, (int, float)) else ""
            parts.append(f"Q: {question}{sim_str}\nA: {answer}")

        return "\n\n".join(parts)

    except httpx.HTTPStatusError as e:
        logger.error(f"HTTP error querying knowledge base via RPC: {e.response.text}")
        return ""
    except httpx.RequestError as e:
        logger.error(f"Network error querying knowledge base via RPC: {e}")
        return ""
    except Exception as e:
        logger.error(f"Unexpected error in match_knowledge: {e}")
        return ""



@app.get("/")
async def root():
    return {
        "status": "Server is running",
        "supabase_connected": SUPABASE_ENABLED,
        "gemini_connected": GEMINI_ENABLED,
    }


@app.post("/api/chat")
async def chat(request: ChatRequest):
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    if not GEMINI_ENABLED or llm is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "AI service is not configured. "
                "Please set the GEMINI_API_KEY environment variable."
            ),
        )

    user_message = request.message.strip()

    logger.info(f"Embedding query: \'{user_message[:60]}...\'")
    vector = embed_query(user_message)
    
    context = ""
    if vector is None:
        logger.warning("Proceeding without embedding — no vector search possible.")
    else:
        logger.info("Searching knowledge base for relevant context...")
        context = match_knowledge(vector)

    context_display = context if context else (
        "No relevant knowledge base entries found. "
        "Politely inform the user and offer to connect them with the team."
    )

    prompt = SYSTEM_PROMPT_TEMPLATE.format(
        context=context_display,
        message=user_message,
        whatsapp=WHATSAPP_LINK,
        email=EMAIL_LINK,
    )

    try:
        logger.info("Invoking Gemini chat model...")
        response = llm.invoke(prompt)
        reply = response.content if hasattr(response, "content") else str(response)
        logger.info("Response generated successfully.")
    except Exception as e:
        logger.error(f"Gemini invocation failed: {e}")
        traceback.print_exc() # Added for debugging
        raise HTTPException(
            status_code=500,
            detail="An error occurred while generating a response. Please try again.",
        )

    return {"response": reply}


@app.post("/api/contact")
async def contact(form: ContactForm):
    if not resend.api_key:
        raise HTTPException(
            status_code=503, 
            detail="Email service is not configured. Please set RESEND_API_KEY."
        )

    html_body = f"""
    <h2>New Enterprise Lead</h2>
    <p><strong>Company Name:</strong> {form.company_name}</p>
    <p><strong>Business Email:</strong> {form.business_email}</p>
    <p><strong>Current Bottlenecks:</strong><br>{form.bottlenecks}</p>
    <p><strong>Specific AI Needs:</strong><br>{form.ai_needs}</p>
    """

    try:
        response = resend.Emails.send({
            "from": "onboarding@resend.dev",
            "to": "connect@stridman.com",
            "subject": f"New Enterprise Lead: {form.company_name}",
            "html": html_body
        })
        return {"status": "success", "message": "Email sent successfully."}
    except Exception as e:
        logger.error(f"Failed to send email via Resend: {e}")
        raise HTTPException(status_code=500, detail="Failed to send email.")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)