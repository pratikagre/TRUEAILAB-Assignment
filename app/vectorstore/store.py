import os
import sqlite3
import json
import uuid
import numpy as np
from datetime import datetime

class SQLiteVectorStore:
    def __init__(self, db_path: str = None):
        if db_path is None:
            # Check if running on Vercel
            if os.getenv("VERCEL") or os.getenv("NOW_BUILDER") or "vercel" in os.getenv("PATH", "").lower():
                db_path = "/tmp/app.db"
            else:
                db_path = "app.db"
        self.db_path = db_path
        self._init_db()

    def _get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        """
        Initializes the SQLite database tables if they do not exist.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # 1. Documents table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL
                )
            """)

            # 2. Chunks table (stores text and binary embedding)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    FOREIGN KEY (document_id) REFERENCES documents (id) ON DELETE CASCADE
                )
            """)

            # 3. Chat history table (for conversation context memory)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS chat_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # 4. Users table (for JWT Authentication)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    username TEXT PRIMARY KEY,
                    password_hash TEXT NOT NULL,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            conn.commit()

    # --- Document & Chunk Storage Functions ---

    def clear_knowledge_base(self):
        """
        Removes all documents and chunks from the database to re-index.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM chunks")
            cursor.execute("DELETE FROM documents")
            conn.commit()

    def add_document(self, title: str, content: str) -> str:
        """
        Adds a source document.
        """
        doc_id = str(uuid.uuid4())
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO documents (id, title, content) VALUES (?, ?, ?)",
                (doc_id, title, content)
            )
            conn.commit()
        return doc_id

    def add_chunk(self, doc_id: str, content: str, embedding: list[float]) -> str:
        """
        Adds a document chunk and its embedding vector.
        """
        chunk_id = str(uuid.uuid4())
        # Convert vector to binary float32 numpy array bytes for space and speed
        embedding_np = np.array(embedding, dtype=np.float32)
        embedding_blob = embedding_np.tobytes()

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO chunks (id, document_id, content, embedding) VALUES (?, ?, ?, ?)",
                (chunk_id, doc_id, content, sqlite3.Binary(embedding_blob))
            )
            conn.commit()
        return chunk_id

    # --- Similarity Search ---

    def similarity_search(self, query_embedding: list[float], top_k: int = 3) -> list[dict]:
        """
        Performs a cosine similarity search against all stored chunks.
        Returns Top-K relevant chunks with similarity scores.
        """
        query_vec = np.array(query_embedding, dtype=np.float32)
        norm_query = np.linalg.norm(query_vec)
        if norm_query == 0:
            return []

        results = []
        with self._get_connection() as conn:
            cursor = conn.cursor()
            # Fetch all chunks and join with document title
            cursor.execute("""
                SELECT c.id, c.content, c.embedding, c.document_id, d.title as doc_title
                FROM chunks c
                JOIN documents d ON c.document_id = d.id
            """)
            
            for row in cursor.fetchall():
                chunk_id = row['id']
                content = row['content']
                doc_title = row['doc_title']
                doc_id = row['document_id']
                embedding_blob = row['embedding']

                # Reconstruct embedding vector from buffer
                chunk_vec = np.frombuffer(embedding_blob, dtype=np.float32)
                norm_chunk = np.linalg.norm(chunk_vec)
                
                if norm_chunk == 0:
                    score = 0.0
                else:
                    dot_product = np.dot(query_vec, chunk_vec)
                    score = float(dot_product / (norm_query * norm_chunk))

                results.append({
                    "chunk_id": chunk_id,
                    "document_id": doc_id,
                    "title": doc_title,
                    "content": content,
                    "score": score
                })

        # Sort by similarity score descending
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    # --- Chat History Functions (Short Memory Persistence) ---

    def add_chat_message(self, session_id: str, role: str, content: str):
        """
        Saves a chat message (user or assistant) in the database.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO chat_history (session_id, role, content) VALUES (?, ?, ?)",
                (session_id, role, content)
            )
            conn.commit()

    def get_chat_history(self, session_id: str, limit: int = 6) -> list[dict]:
        """
        Retrieves the last N messages for a chat session, sorted chronologically.
        (N = 6 is 3 question-answer pairs).
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT role, content 
                FROM chat_history 
                WHERE session_id = ? 
                ORDER BY id DESC 
                LIMIT ?
            """, (session_id, limit))
            
            rows = cursor.fetchall()
            
            # The query retrieved the latest rows first, so we reverse it to chronological order
            history = [{"role": row["role"], "content": row["content"]} for row in reversed(rows)]
            return history

    def clear_chat_history(self, session_id: str):
        """
        Deletes all chat messages associated with a sessionId (for Starting a New Chat).
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM chat_history WHERE session_id = ?", (session_id,))
            conn.commit()

    # --- User Accounts (Auth Bonus Feature) ---

    def create_user(self, username: str, password_hash: str) -> bool:
        """
        Saves a user account. Returns True if successful, False if username already exists.
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "INSERT INTO users (username, password_hash) VALUES (?, ?)",
                    (username, password_hash)
                )
                conn.commit()
            return True
        except sqlite3.IntegrityError:
            return False

    def get_user(self, username: str) -> dict | None:
        """
        Retrieves a user by username.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT username, password_hash FROM users WHERE username = ?", (username,))
            row = cursor.fetchone()
            if row:
                return {"username": row["username"], "password_hash": row["password_hash"]}
        return None
