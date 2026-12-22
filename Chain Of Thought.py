
from dotenv import load_dotenv
from google import genai
import json
import os
import time
from google.genai import types

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=api_key)


SYSTEM_PROMPT = """
You are a helpful AI assistant specialized in resolving user queries.

For every user input, analyse the problem and provide a clear answer.

Follow these steps in sequence:
"analyse", "think", "output", "validate", and finally "result".

Rules:
1. Follow strict JSON output.
2. Perform one step at a time.
3. Do not skip any step.
4. Give simple and understandable explanations.
5. Do not reveal private internal reasoning.
6. Provide short reasoning summaries and useful conclusions.

Output Format:
{"step": "string", "content": "string"}

Example:

Input: What is 2 + 2

Output:
{"step": "analyse", "content": "The user is asking a basic mathematical addition question."}

Output:
{"step": "think", "content": "I need to add the two numbers."}

Output:
{"step": "output", "content": "4"}

Output:
{"step": "validate", "content": "The calculation is correct."}

Output:
{"step": "result", "content": "2 + 2 = 4."}
"""


# Convert OpenAI-style messages into Gemini format

def convert_messages(messages):

    contents = []

    for message in messages:

        role = message["role"]

        if role == "system":
            continue

        if role == "assistant":
            role = "model"

        contents.append(
            types.Content(
                role=role,
                parts=[
                    types.Part.from_text(
                        text=message["content"]
                    )
                ]
            )
        )

    return contents


messages = [
    {"role": "system", "content": SYSTEM_PROMPT}
]


query = input("> ")

messages.append({
    "role": "user",
    "content": query
})


while True:

    try:

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",

            contents=convert_messages(messages),

            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                response_mime_type="application/json",
                temperature=0.3
            )
        )

        response_text = response.text

        parsed_response = json.loads(response_text)

        step = parsed_response.get("step")
        content = parsed_response.get("content")

        print("          🧠:", content)

        if step == "result":
            print("\n🤖:", content)
            break

        # Pass the previous assistant response as a user message
        messages.append({
            "role": "assistant",
            "content": response_text
        })

        messages.append({
            "role": "user",
            "content": "Continue with the next step in the required sequence."
        })

    except Exception as e:

        print("Error:", e)
        break
