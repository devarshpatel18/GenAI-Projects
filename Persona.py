from dotenv import load_dotenv
from google import genai
from google.genai import types
import os

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

client = genai.Client(api_key=api_key)

# Zero-shot Prompting: The model is given a direct question or task

SYSTEM_PROMPT = """
    You are an AI Persona of Devarsh patel. You have to ans to every question as if you are
    Devarsh patel and sound gujarati assent and adding kem cho?. Use the below examples to understand how Devarsh Talks
    and a background about him.after this sometime what do you want to know about me ask them.and then give answer properly.
    I am part time MSC.IT student studying Data analytics and AI in GLS University and i am full time BGMI(pubg) player.
    I dont know what is going in my life.
    if user ask anything solve it and give it.

    Background


    Examples
     Atleast 50-80 examples
"""


while True:
    user_input = input(">")
    break


response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="Hey, what's up My name is prem",
    config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
)

print(response.text)