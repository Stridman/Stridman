import os
import sys
import logging
from dotenv import load_dotenv
import httpx

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("embedding-gen")

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not SUPABASE_URL or not SUPABASE_KEY:
    logger.error("SUPABASE_URL and SUPABASE_KEY must be set in the .env file.")
    sys.exit(1)

if not GEMINI_API_KEY:
    logger.error("GEMINI_API_KEY must be set in the .env file.")
    sys.exit(1)

SUPABASE_HEADERS = {
    "apikey": SUPABASE_KEY,
    "Authorization": f"Bearer {SUPABASE_KEY}",
    "Content-Type": "application/json",
}

try:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    embeddings_model = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",  # Updated model name
        google_api_key=GEMINI_API_KEY,
    )
    logger.info(
        "Google Generative AI Embeddings model initialized "
        "(gemini-embedding-001)."
    )
except ImportError:
    logger.error(
        "The \'langchain-google-genai\' package is not installed. "
        "Install it with: pip install langchain-google-genai"
    )
    sys.exit(1)
except Exception as e:
    logger.error(f"Failed to initialize embeddings model: {e}")
    sys.exit(1)

def fetch_unembedded_records():
    try:
        response = httpx.get(
            f"{SUPABASE_URL}/rest/v1/knowledge_base?embedding=is.null",
            headers=SUPABASE_HEADERS,
            timeout=30,
        )
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as e:
        logger.error(f"HTTP error fetching unembedded records: {e}")
        return []
    except httpx.RequestError as e:
        logger.error(f"Network error fetching unembedded records: {e}")
        return []

def generate_embedding(text: str) -> list:
    try:
        # Pass output_dimensionality to match vector(768) in Supabase
        result = embeddings_model.embed_query(text, output_dimensionality=768)
        return result
    except Exception as e:
        logger.error(f"Embedding generation failed: {e}")
        return None

def update_row_with_embedding(row_id: int, embedding: list):
    try:
        response = httpx.patch(
            f"{SUPABASE_URL}/rest/v1/knowledge_base?id=eq.{row_id}",
            headers=SUPABASE_HEADERS,
            json={"embedding": embedding},
            timeout=30,
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as e:
        logger.error(f"HTTP error updating row {row_id}: {e}")
        raise
    except httpx.RequestError as e:
        logger.error(f"Network error updating row {row_id}: {e}")
        raise

def main():
    logger.info("Fetching records without embeddings...")
    records = fetch_unembedded_records()

    if not records:
        logger.info("All records are already embedded.")
        sys.exit(0)

    total = len(records)
    logger.info(f"Found {total} record(s) to process.")

    success_count = 0
    error_count = 0

    for idx, record in enumerate(records, start=1):
        row_id = record.get("id")
        question = record.get("question", "") or ""
        answer = record.get("answer", "") or ""

        combined_text = f"Q: {question}\nA: {answer}".strip()

        if not combined_text:
            logger.warning(
                f"  [{idx}/{total}] Row {row_id}: "
                "both question and answer are empty — skipping."
            )
            error_count += 1
            continue

        logger.info(f"  [{idx}/{total}] Generating embedding for record {row_id}...")

        embedding = generate_embedding(combined_text)
        if embedding is None:
            logger.error(f"  [{idx}/{total}] Skipping row {row_id} due to embedding error.")
            error_count += 1
            continue

        logger.info(f"  [{idx}/{total}] Updating record {row_id} with embedding (dim={len(embedding)})...")

        try:
            update_row_with_embedding(row_id, embedding)
            success_count += 1
            logger.info(f"  [{idx}/{total}] ✅ Record {row_id} embedded successfully.")
        except Exception:
            error_count += 1

    logger.info("=" * 50)
    logger.info("Embedding generation complete.")
    logger.info(f"  Total processed: {total}")
    logger.info(f"  Successful:      {success_count}")
    logger.info(f"  Errors:          {error_count}")
    logger.info("=" * 50)

    if error_count > 0:
        sys.exit(1)

if __name__ == "__main__":
    main()