
from dotenv import load_dotenv
from google import genai
import os

print("1. Loading environment variables...")

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found!")

print("2. API key found!")

print("3. Connecting to Gemini...")

client = genai.Client(
    api_key=api_key,
    http_options={
        "timeout": 15000
    }
)

print("4. Fetching available models...")

try:
    models = client.models.list()

    print("\nAvailable models:\n")

    count = 0

    for model in models:
        print(model.name)
        count += 1

    print(f"\nTotal models: {count}")

except Exception as e:
    print("\nError occurred:", e)

print("\nProgram finished!")
