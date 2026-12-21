import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv(".env")
key = os.getenv("GROQ_API_KEY")
model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
print("Key present:", bool(key), "| Model:", model)

client = Groq(api_key=key)
resp = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "Reply with OK"}],
    max_tokens=10,
)
print("Reply:", resp.choices[0].message.content)
