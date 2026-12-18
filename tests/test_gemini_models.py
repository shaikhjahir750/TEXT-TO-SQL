import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
client = genai.Client(api_key=api_key)

print("=== Gemini Models ===")
for m in client.models.list():
    name = getattr(m, "name", "")
    display = getattr(m, "display_name", "")
    print(f"- {name}  ({display})")