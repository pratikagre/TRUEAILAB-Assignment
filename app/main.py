import os
import json
import logging
import sqlite3
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.routes import health, auth, chat
from app.vectorstore.store import SQLiteVectorStore
from app.utils.chunker import chunk_text
from app.services.embedding import EmbeddingService

# Setup logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Talk-a-Tive GenAI Assistant",
    description="Production-grade GenAI Chat Assistant with RAG, SQLite store, and JWT auth.",
    version="1.0.0"
)

# 1. Configure CORS for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. Register custom Pydantic validation error handler
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    """
    Custom exception handler to return clean structured errors as specified:
    { "error": "Message field is required" }
    """
    errors = exc.errors()
    if errors:
        first_err = errors[0]
        loc = first_err.get("loc", [])
        field = loc[-1] if loc else "payload"
        msg = first_err.get("msg", "invalid field")
        
        # Format the error message beautifully
        if "missing" in msg or "required" in msg.lower():
            error_message = f"{str(field)} field is required"
        else:
            error_message = f"{str(field)} field: {msg}"
            
        return JSONResponse(
            status_code=400,
            content={"error": error_message}
        )
    return JSONResponse(
        status_code=400,
        content={"error": "Invalid request payload"}
    )

# 3. Include API routers
app.include_router(health.router)
app.include_router(auth.router)
app.include_router(chat.router)

# 4. Mount static frontend files for production deployment
# (This allows the application to be deployed as a single unified service!)
frontend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))
if os.path.exists(frontend_dir):
    app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")

# 5. Startup Database initialization & Document Indexing
@app.on_event("startup")
def startup_indexing():
    logger.info("Starting up Talk-a-Tive Assistant API...")
    
    # Initialize DB (creates tables)
    db = SQLiteVectorStore()
    
    # Check if documents are already indexed
    has_data = False
    try:
        with sqlite3.connect(db.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM chunks")
            count = cursor.fetchone()[0]
            if count > 0:
                has_data = True
                logger.info(f"Database already contains {count} indexed vector chunks. Skipping startup indexing.")
    except Exception as e:
        logger.error(f"Error checking chunk counts: {e}")

    # Index docs.json on startup if DB is empty
    if not has_data:
        docs_path = "docs.json"
        if not os.path.exists(docs_path):
            logger.warning(f"Knowledge base file '{docs_path}' not found. Indexing skipped.")
            return

        logger.info(f"Indexing '{docs_path}' into persistent SQLite Vector Store...")
        
        try:
            # Initialize embedding service
            embedding_service = EmbeddingService()
            
            with open(docs_path, "r", encoding="utf-8") as f:
                documents = json.load(f)
                
            for doc_idx, doc in enumerate(documents):
                title = doc.get("title", f"Doc {doc_idx}")
                content = doc.get("content", "")
                
                if not content.strip():
                    continue

                # Add main document entry
                logger.info(f"Indexing Document: '{title}'...")
                doc_id = db.add_document(title, content)
                
                # Chunk document
                chunks = chunk_text(content, chunk_size=1500, chunk_overlap=150)
                logger.info(f"Split document '{title}' into {len(chunks)} chunks.")
                
                # Embed and store each chunk
                for chunk_idx, chunk in enumerate(chunks):
                    logger.info(f"Generating embedding for chunk {chunk_idx+1}/{len(chunks)}...")
                    embedding = embedding_service.embed_text(chunk, is_query=False)
                    
                    db.add_chunk(
                        doc_id=doc_id,
                        content=chunk,
                        embedding=embedding
                    )
            logger.info("Startup indexing completed successfully!")
            
        except Exception as e:
            logger.error(
                f"Startup indexing failed: {e}. "
                "The server will continue to boot, but RAG queries may fail until "
                "API keys are correctly set in your environment configuration."
            )
