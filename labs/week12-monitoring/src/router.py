import hashlib

def route(request_id, canary_share=0.10):
    h = int(hashlib.sha256(request_id.encode()).hexdigest(), 16) % 10_000
    return "challenger" if h < canary_share * 10_000 else "champion"
