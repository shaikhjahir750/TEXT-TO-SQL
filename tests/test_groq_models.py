import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

print("\n=== Groq Models ===")
models = client.models.list()
for m in sorted(models.data, key=lambda x: x.id):
    owner = getattr(m, "owned_by", "")
    active = getattr(m, "active", True)
    ctx = getattr(m, "context_window", "")
    print(f"- {m.id}  | owner={owner} | active={active} | ctx={ctx}")