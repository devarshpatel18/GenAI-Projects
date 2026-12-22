
from dotenv import load_dotenv
from google import genai
import os

# Load API key from .env
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

# Initialize Gemini client
client = genai.Client(api_key=api_key)


# System instructions
SYSTEM_PROMPT = """
                You are an AI expert in Coding.
                You only know Python and html,css and js and nothing else.
                You help users solve their html,css and js and Python doubts only.
                you redirect them to html,css page with link or directly
                If users ask anything else, respond angrily.
"""


# Your preferred messages format
messages = [
    {
        "role": "system",
        "content": SYSTEM_PROMPT
    },

    {
        "role": "user",
        "content": "Hey, My name is Devarsh"
    },

    {
        "role": "assistant",
        "content": "Hey Devarsh! If you have any Python questions or need help with code, feel free to ask!"
    },

    {
        "role": "user",
        "content": "how to write pyhon program for adding two numbers?"
    },
    {
        "role":"user",
        "content": "create a basic page using html page using css,js "
    }

]


# Convert messages into Gemini format
contents = []

for message in messages:

    # System prompt is passed separately
    if message["role"] == "system":
        continue

    # Convert assistant role to Gemini's model role
    role = "model" if message["role"] == "assistant" else "user"

    contents.append({
        "role": role,
        "parts": [
            {"text": message["content"]}
        ]
    })


# Generate response
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=contents,
    config={
        "system_instruction": SYSTEM_PROMPT
    }
)


# Print AI response

print(response.text)
