def format_history(history_list: list[dict]) -> str:
    """
    Formats the conversation history list into a clean chronological text block.
    Example:
        User: How can I reset my password?
        Assistant: You can reset it in Settings > Security.
    """
    if not history_list:
        return "No previous conversation history."
        
    formatted = []
    for msg in history_list:
        role = "User" if msg["role"] == "user" else "Assistant"
        formatted.append(f"{role}: {msg['content']}")
        
    return "\n".join(formatted)

def build_rag_prompt(retrieved_context: str, history_text: str, user_question: str) -> str:
    """
    Assembles the RAG-grounded prompt including retrieved context, chat history, and the new question.
    Strictly instructs the model to only use the provided context to guarantee zero hallucination.
    """
    return f"""You are a helpful customer support assistant for "Talk-a-Tive" (our collaborative workspace & chat SaaS application).

Use ONLY the provided Context to answer the User's Question. Do not use any outside knowledge.
If the Context does not contain enough information to answer the question, state exactly: "I could not find enough information in the knowledge base to answer this question."

Context:
{retrieved_context}

Conversation History:
{history_text}

Question:
{user_question}

Answer:"""
