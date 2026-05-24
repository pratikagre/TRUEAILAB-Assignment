import os
from dotenv import load_dotenv

load_dotenv()

PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()
GEMINI_KEY = os.getenv("GEMINI_API_KEY", "")
OPENAI_KEY = os.getenv("OPENAI_API_KEY", "")

class LLMService:
    def __init__(self):
        self.provider = PROVIDER
        self._setup_clients()

    def _setup_clients(self):
        if self.provider == "gemini":
            if not GEMINI_KEY:
                raise ValueError("GEMINI_API_KEY is required for Gemini provider.")
            try:
                import google.generativeai as genai
                genai.configure(api_key=GEMINI_KEY)
                self.genai_client = genai
                # We use gemini-1.5-flash or gemini-2.5-flash as the standard fast LLM
                self.gemini_model = "gemini-1.5-flash"
            except ImportError:
                raise ImportError("google-generativeai library is required.")
        elif self.provider == "openai":
            if not OPENAI_KEY:
                raise ValueError("OPENAI_API_KEY is required for OpenAI provider.")
            try:
                from openai import OpenAI
                self.openai_client = OpenAI(api_key=OPENAI_KEY, timeout=10.0)
            except ImportError:
                raise ImportError("openai library is required.")
        else:
            raise ValueError(f"Unsupported LLM_PROVIDER: {self.provider}")

    def generate_response(self, prompt: str) -> tuple[str, int]:
        """
        Queries the configured LLM API (Gemini or OpenAI) with the assembled prompt.
        Ensures a temperature of 0.2 for low-hallucination, strictly grounded outputs.
        Returns:
            Tuple[str, int]: (model_reply_text, total_tokens_used)
        """
        if self.provider == "gemini":
            try:
                model = self.genai_client.GenerativeModel(self.gemini_model)
                config = self.genai_client.types.GenerationConfig(
                    temperature=0.2
                )
                
                # Make the API call with a 10s request timeout
                response = model.generate_content(
                    prompt,
                    generation_config=config,
                    request_options={"timeout": 10.0}
                )
                
                # Extract token usage metadata safely
                tokens = 0
                if hasattr(response, 'usage_metadata') and response.usage_metadata:
                    tokens = response.usage_metadata.total_token_count

                return response.text, tokens
                
            except Exception as e:
                error_msg = str(e)
                if "API_KEY_INVALID" in error_msg or "invalid key" in error_msg.lower() or "400" in error_msg:
                    raise RuntimeError("Invalid Gemini API key provided. Check your GEMINI_API_KEY.")
                elif "quota" in error_msg.lower() or "429" in error_msg:
                    raise RuntimeError("Gemini API rate limit exceeded or quota reached.")
                elif "timeout" in error_msg.lower() or "deadline" in error_msg.lower():
                    raise RuntimeError("Request to Gemini API timed out (10s limit). Please try again.")
                raise RuntimeError(f"Gemini LLM API Error: {error_msg}")

        elif self.provider == "openai":
            try:
                response = self.openai_client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": "You are a helpful customer support assistant. Use only the provided context to answer questions."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.2,
                    timeout=10.0 # 10 seconds timeout
                )
                
                reply = response.choices[0].message.content
                tokens = response.usage.total_tokens if response.usage else 0
                return reply, tokens
                
            except Exception as e:
                error_msg = str(e)
                if "Incorrect API key" in error_msg or "invalid_api_key" in error_msg or "401" in error_msg:
                    raise RuntimeError("Invalid OpenAI API key provided. Check your OPENAI_API_KEY.")
                elif "rate limit" in error_msg.lower() or "429" in error_msg:
                    raise RuntimeError("OpenAI API rate limit exceeded.")
                elif "timeout" in error_msg.lower() or "timed out" in error_msg.lower():
                    raise RuntimeError("Request to OpenAI API timed out (10s limit). Please try again.")
                raise RuntimeError(f"OpenAI LLM API Error: {error_msg}")
