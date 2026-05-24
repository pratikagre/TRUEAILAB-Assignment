import os
from dotenv import load_dotenv

load_dotenv()

# Global provider setting: "gemini" or "openai"
PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()
GEMINI_KEY = os.getenv("GEMINI_API_KEY", "")
OPENAI_KEY = os.getenv("OPENAI_API_KEY", "")

class EmbeddingService:
    def __init__(self):
        self.provider = PROVIDER
        self._setup_clients()

    def _setup_clients(self):
        if self.provider == "gemini":
            if not GEMINI_KEY:
                raise ValueError("GEMINI_API_KEY environment variable is not set.")
            try:
                import google.generativeai as genai
                genai.configure(api_key=GEMINI_KEY)
                self.genai_client = genai
            except ImportError:
                raise ImportError("google-generativeai library is required. Please install it using 'pip install google-generativeai'.")
        elif self.provider == "openai":
            if not OPENAI_KEY:
                raise ValueError("OPENAI_API_KEY environment variable is not set.")
            try:
                from openai import OpenAI
                self.openai_client = OpenAI(api_key=OPENAI_KEY)
            except ImportError:
                raise ImportError("openai library is required. Please install it using 'pip install openai'.")
        else:
            raise ValueError(f"Unsupported LLM_PROVIDER: {self.provider}. Use 'gemini' or 'openai'.")

    def embed_text(self, text: str, is_query: bool = False) -> list[float]:
        """
        Generates a vector embedding for the given text.
        Automatically uses either Gemini text-embedding-004 or OpenAI text-embedding-3-small.
        """
        if not text or not text.strip():
            raise ValueError("Cannot embed empty text or whitespace.")

        if self.provider == "gemini":
            task_type = "retrieval_query" if is_query else "retrieval_document"
            try:
                result = self.genai_client.embed_content(
                    model="models/text-embedding-004",
                    contents=text,
                    task_type=task_type
                )
                return result['embedding']
            except Exception as e:
                # Catch invalid keys or API outages
                error_msg = str(e)
                if "API_KEY_INVALID" in error_msg or "invalid key" in error_msg.lower() or "400" in error_msg:
                    raise RuntimeError("Invalid Gemini API key provided. Check your GEMINI_API_KEY in .env.")
                elif "quota" in error_msg.lower() or "429" in error_msg:
                    raise RuntimeError("Gemini API rate limit exceeded or quota reached.")
                raise RuntimeError(f"Gemini Embedding API Error: {error_msg}")
                
        elif self.provider == "openai":
            try:
                response = self.openai_client.embeddings.create(
                    input=[text],
                    model="text-embedding-3-small"
                )
                return response.data[0].embedding
            except Exception as e:
                error_msg = str(e)
                if "Incorrect API key" in error_msg or "invalid_api_key" in error_msg or "401" in error_msg:
                    raise RuntimeError("Invalid OpenAI API key provided. Check your OPENAI_API_KEY in .env.")
                elif "rate limit" in error_msg.lower() or "429" in error_msg:
                    raise RuntimeError("OpenAI API rate limit exceeded.")
                raise RuntimeError(f"OpenAI Embedding API Error: {error_msg}")
