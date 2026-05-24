from fastapi import APIRouter, HTTPException, status
from app.models.schemas import UserRegisterRequest, UserLoginRequest, TokenResponse
from app.utils.auth_helper import hash_password, verify_password, create_access_token
from app.vectorstore.store import SQLiteVectorStore

router = APIRouter(prefix="/api/auth", tags=["auth"])
db = SQLiteVectorStore()

@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
def register(payload: UserRegisterRequest):
    """
    Registers a new user account, hashes their password, stores it in SQLite,
    and returns a signed JWT access token for immediate login.
    """
    username = payload.username.strip().lower()
    
    # 1. Check if user already exists
    existing_user = db.get_user(username)
    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username already taken"
        )
        
    # 2. Hash password & save user
    hashed = hash_password(payload.password)
    success = db.create_user(username, hashed)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not register user. Please try again."
        )
        
    # 3. Create access token & login automatically
    access_token = create_access_token(data={"sub": username})
    
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "username": username
    }

@router.post("/login", response_model=TokenResponse)
def login(payload: UserLoginRequest):
    """
    Authenticates a user's password and returns a signed JWT access token.
    """
    username = payload.username.strip().lower()
    
    # 1. Fetch user
    user = db.get_user(username)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password"
        )
        
    # 2. Verify password
    if not verify_password(payload.password, user["password_hash"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password"
        )
        
    # 3. Create access token
    access_token = create_access_token(data={"sub": username})
    
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "username": username
    }
