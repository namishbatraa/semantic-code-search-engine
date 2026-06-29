import hashlib
import time
import jwt


def hash_password(password: str) -> str:
    """Hash a plain text password using SHA-256."""
    return hashlib.sha256(password.encode()).hexdigest()


def verify_password(plain: str, hashed: str) -> bool:
    """Verify a plain text password against a stored hash."""
    return hash_password(plain) == hashed


def generate_jwt_token(user_id: int, secret: str, expires_in: int = 3600) -> str:
    """Generate a JWT token for a given user with expiry."""
    payload = {
        "user_id": user_id,
        "exp": time.time() + expires_in
    }
    return jwt.encode(payload, secret, algorithm="HS256")


def decode_jwt_token(token: str, secret: str) -> dict:
    """Decode and validate a JWT token, returning the payload."""
    return jwt.decode(token, secret, algorithms=["HS256"])


def rate_limiter(max_calls: int, period: int):
    """Decorator to limit how many times a function can be called per period."""
    calls = []

    def decorator(func):
        def wrapper(*args, **kwargs):
            now = time.time()
            calls[:] = [c for c in calls if now - c < period]
            if len(calls) >= max_calls:
                raise Exception("Rate limit exceeded")
            calls.append(now)
            return func(*args, **kwargs)
        return wrapper
    return decorator


def paginate_results(items: list, page: int, page_size: int) -> dict:
    """Paginate a list of items and return current page with metadata."""
    total = len(items)
    start = (page - 1) * page_size
    end = start + page_size
    return {
        "data": items[start:end],
        "page": page,
        "page_size": page_size,
        "total": total,
        "total_pages": (total + page_size - 1) // page_size
    }
