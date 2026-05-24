from pydantic import BaseModel, Field
from typing import Optional

class ChatRequest(BaseModel):
    sessionId: str = Field(..., description="Unique session identifier for chat history tracking")
    message: str = Field(..., min_length=1, description="The user's query message to the assistant")

class ChatResponse(BaseModel):
    reply: str = Field(..., description="Grounded response from the RAG pipeline")
    tokensUsed: Optional[int] = Field(0, description="Total tokens used by LLM API call")
    retrievedChunks: int = Field(..., description="Number of retrieved chunks used as grounding context")

class UserRegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=50, description="Unique username")
    password: str = Field(..., min_length=6, description="User password (min 6 characters)")

class UserLoginRequest(BaseModel):
    username: str = Field(..., description="Username")
    password: str = Field(..., description="Password")

class TokenResponse(BaseModel):
    accessToken: str = Field(..., alias="access_token", description="Signed JWT access token")
    tokenType: str = Field("bearer", alias="token_type", description="OAuth2 token type")
    username: str = Field(..., description="Authenticated username")

    class Config:
        populate_by_name = True
