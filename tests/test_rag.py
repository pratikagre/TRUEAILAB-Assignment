import os
import pytest
import numpy as np
from app.utils.chunker import chunk_text
from app.utils.auth_helper import hash_password, verify_password, create_access_token, verify_access_token
from app.models.schemas import ChatRequest
from app.vectorstore.store import SQLiteVectorStore

# 1. Test Chunking Utility
def test_chunker_basic():
    text = "Paragraph one is short. Paragraph two is also short."
    # With a small chunk size of 30, it will split into multiple chunks
    chunks = chunk_text(text, chunk_size=30, chunk_overlap=5)
    assert len(chunks) >= 2
    assert "Paragraph" in chunks[0]

def test_chunker_long_text():
    # Large contiguous block
    text = " ".join(["word"] * 500)  # 500 words is ~2500 characters
    chunks = chunk_text(text, chunk_size=1000, chunk_overlap=100)
    assert len(chunks) > 1
    assert len(chunks[0]) <= 1000

# 2. Test Auth Helper Security
def test_password_hashing():
    password = "secretpassword123"
    hashed = hash_password(password)
    assert hashed != password
    assert verify_password(password, hashed) is True
    assert verify_password("wrongpassword", hashed) is False

def test_jwt_tokens():
    payload = {"sub": "testuser1"}
    token = create_access_token(payload)
    assert token is not None
    decoded = verify_access_token(token)
    assert decoded is not None
    assert decoded["sub"] == "testuser1"

# 3. Test Pydantic Models Validation
def test_chat_request_validation():
    # Valid model
    req = ChatRequest(sessionId="session123", message="How do I reset password?")
    assert req.sessionId == "session123"
    assert req.message == "How do I reset password?"

    # Invalid models (should raise ValueError)
    with pytest.raises(ValueError):
        ChatRequest(sessionId="session123")  # missing message
    with pytest.raises(ValueError):
        ChatRequest(sessionId="session123", message="")  # message too short

# 4. Test SQLite Storage (Using a temporary database file)
@pytest.fixture
def temp_db():
    db_file = "test_temp.db"
    if os.path.exists(db_file):
        try:
            os.remove(db_file)
        except Exception:
            pass
    store = SQLiteVectorStore(db_path=db_file)
    yield store
    # On Windows, file locks can prevent teardown deletion.
    # We swallow the error during teardown since the next run will clean it.
    if os.path.exists(db_file):
        try:
            os.remove(db_file)
        except Exception:
            pass

def test_database_chat_history(temp_db):
    session_id = "test_session_id"
    temp_db.add_chat_message(session_id, "user", "Hello assistant!")
    temp_db.add_chat_message(session_id, "assistant", "Hello human!")
    
    history = temp_db.get_chat_history(session_id, limit=5)
    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[0]["content"] == "Hello assistant!"
    assert history[1]["role"] == "assistant"
    assert history[1]["content"] == "Hello human!"

def test_database_vector_similarity(temp_db):
    doc_id = temp_db.add_document("Test Doc", "We love implementing vector search in SQLite databases.")
    fake_vector = [0.1, 0.2, 0.3, 0.4]
    temp_db.add_chunk(doc_id, "We love implementing vector search in SQLite databases.", fake_vector)
    
    results = temp_db.similarity_search(fake_vector, top_k=1)
    assert len(results) == 1
    assert results[0]["title"] == "Test Doc"
    assert results[0]["content"] == "We love implementing vector search in SQLite databases."
    assert abs(results[0]["score"] - 1.0) < 1e-5
