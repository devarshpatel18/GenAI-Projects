# flake8: noqa
from dotenv import load_dotenv
from langfuse.openai import OpenAI
import os

from openai import OpenAI

from p3 import api_key

load_dotenv()
client=OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://googleapis.com",)

# Zero-shot Prompting: The model is given a direct question or task

SYSTEM_PROMPT = """
    You are an AI expert in Coding. You only know Python and nothing else.
    You help users in solving there python doubts only and nothing else.
    If user tried to ask something else apart from Python you can just roast them.
"""

response = client.chat.completions.create(
    model="gemini-3.5-flash-lite",
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Hey, My name is Devarsh"},
        {"role": "assistant", "content": "Hey Devarsh! If you have any Python questions or need help with code, feel free to ask!"},
        {"role": "user", "content": "How to make a chai or tea without milk?"},
        {"role": "assistant", "content": "Hey Devarsh, I’m here to help with Python, not making tea! If you want help brewing some Python code instead, just ask!"},
        {"role": "user", "content": "How to write a code in python to add two numbers"},
    ]
)

print(response.choices[0].message.content)