import os
import logging
from fastapi import APIRouter, HTTPException, status
from app.models.schemas import ChatRequest, ChatResponse
from app.services.embedding import EmbeddingService
from app.services.llm_service import LLMService
from app.vectorstore.store import SQLiteVectorStore
from app.prompts.templates import build_rag_prompt, format_history
from dotenv import load_dotenv

load_dotenv()

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["chat"])
db = SQLiteVectorStore()

# Load RAG configs from env
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.70"))
TOP_K = int(os.getenv("TOP_K", "3"))

# Initialize services lazily or on import
try:
    embedding_service = EmbeddingService()
    llm_service = LLMService()
except Exception as e:
    logger.error(f"Failed to initialize AI services: {e}")
    embedding_service = None
    llm_service = None

@router.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest):
    """
    Core RAG Chat Endpoint.
    1. Validates request payload.
    2. Generates embedding for user query.
    3. Performs cosine similarity search on persistent SQLite store.
    4. Applies similarity threshold for safety grounding.
    5. Formats the last 3-5 message pairs from persistent history.
    6. Builds prompt and invokes LLM (Gemini or OpenAI).
    7. Logs all actions, similarity scores, and token counts.
    """
    # Safety Check: check if services are active
    if embedding_service is None or llm_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AI services are currently unavailable. Please verify API keys in your .env file."
        )

    session_id = payload.sessionId.strip()
    message = payload.message.strip()

    if not message:
        raise HTTPException(
            status_code=status.HTTP_420_METHOD_FAILURE,
            detail="Message field is required"
        )

    # Vercel Serverless Database check: if chunks are empty, trigger indexing dynamically!
    try:
        import sqlite3
        with sqlite3.connect(db.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM chunks")
            count = cursor.fetchone()[0]
            if count == 0:
                logger.info("Serverless database empty. Triggering dynamic on-demand indexing...")
                from app.main import startup_indexing
                startup_indexing()
    except Exception as index_err:
        logger.error(f"On-demand indexing check failed: {index_err}")

    try:
        # 1. Generate query embedding
        logger.info(f"Generating embedding for query: '{message[:50]}...'")
        query_embedding = embedding_service.embed_text(message, is_query=True)

        # 2. Perform Cosine Similarity Search in SQLite database (Retrieval before LLM)
        logger.info(f"Searching database with top_k={TOP_K}...")
        retrieved_chunks = db.similarity_search(query_embedding, top_k=TOP_K)

        # 3. Log similarity scores as required by evaluation
        for idx, chunk in enumerate(retrieved_chunks):
            logger.info(f"Retrieved Chunk #{idx+1}: Doc='{chunk['title']}', Score={chunk['score']:.4f}, Content='{chunk['content'][:60]}...'")

        # 4. Check if we have chunks and if the highest similarity score meets our threshold
        is_grounded = False
        top_score = 0.0
        if retrieved_chunks:
            top_score = retrieved_chunks[0]["score"]
            if top_score >= SIMILARITY_THRESHOLD:
                is_grounded = True

        logger.info(f"Top similarity score is {top_score:.4f} (Threshold: {SIMILARITY_THRESHOLD}). Grounded retrieval: {is_grounded}")

        # 5. Format conversation history (Retrieve last 6 messages = 3 QA pairs)
        chat_history_list = db.get_chat_history(session_id, limit=6)
        history_text = format_history(chat_history_list)

        # 6. Check grounding threshold and construct response
        if not is_grounded:
            # Under similarity threshold: return grounded fallback immediately (no LLM charge)
            reply = "I could not find enough information in the knowledge base to answer this question. Please refine your query."
            tokens_used = 0
            num_retrieved = 0
            
            # Save the exchange to history anyway to maintain query flow
            db.add_chat_message(session_id, "user", message)
            db.add_chat_message(session_id, "assistant", reply)
            
            logger.info("Similarity below threshold. Returned safe fallback response.")
            
            return ChatResponse(
                reply=reply,
                tokensUsed=tokens_used,
                retrievedChunks=num_retrieved
            )

        # 7. Build context block from top K retrieved chunks
        context_blocks = []
        for chunk in retrieved_chunks:
            # We only use chunks that met the threshold, or simply top K if grounded
            if chunk["score"] >= SIMILARITY_THRESHOLD:
                context_blocks.append(f"Document: {chunk['title']}\nContent: {chunk['content']}")
        
        retrieved_context = "\n\n".join(context_blocks)
        num_retrieved = len(context_blocks)

        # 8. Assemble RAG grounded prompt
        prompt = build_rag_prompt(retrieved_context, history_text, message)

        # 9. Call LLM
        logger.info(f"Querying active LLM provider ({llm_service.provider}) with grounded prompt...")
        reply, tokens_used = llm_service.generate_response(prompt)
        
        # 10. Persist user message and assistant reply to DB
        db.add_chat_message(session_id, "user", message)
        db.add_chat_message(session_id, "assistant", reply)

        logger.info(f"Reply generated successfully. Tokens used: {tokens_used}")

        return ChatResponse(
            reply=reply,
            tokensUsed=tokens_used,
            retrievedChunks=num_retrieved
        )

    except ValueError as val_err:
        logger.error(f"Validation/Input Error: {val_err}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(val_err)
        )
    except RuntimeError as run_err:
        logger.error(f"API Client Runtime Error: {run_err}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(run_err)
        )
    except Exception as e:
        logger.error(f"Unexpected RAG Pipeline Failure: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An unexpected server error occurred: {str(e)}"
        )

@router.post("/chat/clear")
def clear_chat(payload: dict):
    """
    Clears the conversation context for a sessionId.
    """
    session_id = payload.get("sessionId")
    if not session_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="sessionId is required"
        )
    
    db.clear_chat_history(session_id)
    return {"status": "success", "message": f"Chat history cleared for session {session_id}"}
