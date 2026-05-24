from fastapi import APIRouter

router = APIRouter()

@router.get("/health")
def health_check():
    """
    Standard health check endpoint.
    Returns:
        JSON object with status healthy.
    """
    return {"status": "healthy"}
