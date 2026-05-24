# Talk-a-Tive | Production-Grade GenAI Chat Assistant with RAG

A state-of-the-art, production-ready GenAI Chat Assistant built using **FastAPI** (Python), **SQLite** (Persistent Vector & Transactional DB), and **Vanilla HTML5/CSS3/JavaScript** with a high-fidelity glassmorphic user interface.

This application implements a complete **Retrieval-Augmented Generation (RAG)** pipeline grounded in a custom SaaS customer support knowledge base. It includes persistent conversation history, strict hallucination controls via similarity thresholds, multi-document search capabilities, and JWT authentication.

---

## 🚀 Key Features & High-Level Architecture

```
                                    +----------------------------------+
                                    |     Interactive Chat Frontend     |
                                    |   (HTML / Glassmorphic CSS / JS) |
                                    +-----------------+----------------+
                                                      |
                                         (POST /api/chat with JWT)
                                                      v
                                    +-----------------+----------------+
                                    |     FastAPI Backend Router       |
                                    |       (app/routes/chat.py)       |
                                    +-----------------+----------------+
                                                      |
                                   (1. Query Text)    |    (3. Top-K Chunks with Similarity)
                                         v            |                  ^
                      +------------------+---------+  |                  |
                      |   Embedding Generation    |  |                  |
                      |   (Gemini/OpenAI API)      |  |                  |
                      +------------------+---------+  |                  |
                                         |            |                  |
                             (2. Vector) |            |                  |
                                         v            v                  |
                                   +-----+------------+------------------+----+
                                   |       SQLite Persistent Database         |
                                   |  (Documents / Embeddings / Messages /   |
                                   |     Users Credentials Hashed)            |
                                   +------------------+-----------------------+
                                                      |
                                                      | (4. Build Grounded Prompt with Context)
                                                      v
                                   +------------------+-----------------------+
                                   |         LLM Generation API               |
                                   |     (Gemini-2.5 / GPT-4o-Mini)           |
                                   +------------------+-----------------------+
                                                      |
                                                      v (5. Respond to Client)
                                            [Grounded Reply Bubble]
```

### 💎 Core Architecture Deliverables
1. **Document Knowledge Base (`docs.json`)**: Contains 8 detailed support guides covering account security, notifications, billing, video calls, Slack integration, and shortcuts for a fictional SaaS chat tool named **"Talk-a-Tive"**.
2. **Text Chunking Engine (`app/utils/chunker.py`)**: A character-based chunking utility that splits long documents into 300–500 token windows (~1500 characters) while maintaining paragraph structure and keeping a overlap of 150 characters to preserve boundary semantic context.
3. **SQLite Vector Storage (`app/vectorstore/store.py`)**: Stores source documents, chunk nodes, and raw coordinate embeddings. Embeddings are serialized efficiently as binary blobs (`float32` byte strings) in the DB, reducing storage size and avoiding heavy external vector DB installations.
4. **NumPy Cosine Similarity (`app/vectorstore/store.py`)**: Computes the exact mathematical similarity between a user's question embedding and all document chunks dynamically:
   $$\text{Similarity}(A, B) = \frac{A \cdot B}{\|A\| \|B\|}$$
5. **Grounded Safe Fallbacks**: Implements a safety threshold of `0.70`. If the similarity score of the top-ranked chunk falls below this, the system returns a safe, ungrounded fallback without incurring LLM generation token charges:
   *`"I could not find enough information in the knowledge base to answer this question. Please refine your query."`*
6. **LLM Temperature Configuration**: Configured strictly with a low temperature of `0.2` for both Gemini (`gemini-1.5-flash`) and OpenAI (`gpt-4o-mini`) to suppress hallucinations and force alignment with the retrieved text context.
7. **JWT Token Authentication (Bonus Feature)**: Standard JSON Web Token signing (`HS256`) and secure password hashing using `bcrypt` to protect individual chat session data.
8. **Chat Memory Persistence (Bonus Feature)**: Persists and formats the last 3–5 question-answer pairs chronologically from SQLite based on the user's `sessionId`, ensuring that the assistant retains short-term memory while maintaining context.

---

## 🛠️ Environment Configuration & Requirements

The project uses absolute zero external database services or heavyweight native visual installations. 

### 1. Requirements

Verify that you have Python 3.10+ installed. Install the Python dependencies:

```bash
pip install -r requirements.txt
```

*Important Python packages included:*
* `fastapi` & `uvicorn` (ASGI API Framework and server)
* `numpy` (Fast vector calculations)
* `scikit-learn` (Standard ML validations)
* `google-generativeai` (Official Google Gemini SDK)
* `openai` (Official OpenAI SDK)
* `pyjwt` & `bcrypt` (Secure JWT Authentication)
* `python-dotenv` (Local environment parser)

### 2. Setting up the `.env` Configuration File

Create a `.env` file in the root directory (use `.env.example` as a template):

```ini
# Server Setup
PORT=8000
HOST=0.0.0.0

# Active LLM/Embedding Provider ("gemini" or "openai")
LLM_PROVIDER=gemini

# Provider API Keys
GEMINI_API_KEY=AIzaSyD_your_gemini_key_here
OPENAI_API_KEY=sk-proj-your_openai_key_here

# RAG Configuration Settings
SIMILARITY_THRESHOLD=0.70
TOP_K=3

# JWT Token Settings
JWT_SECRET=any_strong_random_string_key_here
JWT_ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=60
```

---

## ⚡ Running & Deploying the Application

### 1. Running Locally
Run the FastAPI development server from your terminal:

```bash
uvicorn app.main:app --reload --port 8000
```

Once the server initializes:
* **Initial Startup Indexing**: The backend automatically loads the `docs.json` knowledge base, splits them into overlapping chunks, generates embeddings using your configured provider, and indexes them into the local persistent `app.db` SQLite database file.
* **Interactive Web App**: Open your browser to [http://localhost:8000](http://localhost:8000) to view the Chat Assistant!
* **Swagger Interactive Docs**: Open [http://localhost:8000/docs](http://localhost:8000/docs) to inspect the API endpoints interactively.

### 2. Production Deployment
This application mounts the `frontend/` directory statically. This means it compiles as a single, lightweight Python package that is ready to deploy on any hosting provider such as **Render**, **Railway**, or **AWS**:
* Set up a Web Service on your provider.
* Configure the base environment variables (`GEMINI_API_KEY`, `LLM_PROVIDER`, etc.).
* Set Build Command to: `pip install -r requirements.txt`
* Set Start Command to: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`

---

## 🧩 In-Depth RAG Logic & Prompt Reasoning

### 1. Indexing & Embedding Strategy
To support dynamic queries, all documents are split using character limits to approximate token lengths.
* We generate embeddings using **Gemini `text-embedding-004`** (yielding 768-dimensional vectors) or **OpenAI `text-embedding-3-small`** (yielding 1536-dimensional vectors).
* The float vectors are stored in SQLite as raw binary buffers (`float32` byte strings) which is a production practice saving over 70% storage space compared to JSON arrays.

### 2. Prompt Engineering
The grounding system binds the LLM to prevent hallucinating. The system prompt injected into the LLM context is structured as follows:

```
You are a helpful customer support assistant for "Talk-a-Tive".

Use ONLY the provided Context to answer the User's Question. Do not use any outside knowledge.
If the Context does not contain enough information to answer the question, state exactly: "I could not find enough information in the knowledge base to answer this question."

Context:
{retrieved_context}

Conversation History:
{history_text}

Question:
{user_question}

Answer:
```

### 3. Conversation Continuity
By caching history directly in SQLite, the backend retrieves up to 6 past messages associated with the `sessionId`. The context is formatted chronologically and injected into the prompt dynamically, allowing follow-ups like:
* *User: "How do I reset my password?"*
* *Assistant: "Navigate to Settings > Security..."*
* *User: "Where is that setting?"*
* *Assistant: (Uses context of resetting password to understand "that setting" as security settings).*

---

## 🧪 Validation & Test Suite

Run the automated test suite to verify the RAG indexing, chunker boundaries, model validations, and SQLite history tracking:

```bash
pytest
```
