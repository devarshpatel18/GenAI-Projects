
from dotenv import load_dotenv
from google import genai
from google.genai import types
import json
import requests
import os
import subprocess
import shlex


# ==========================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
model_name = os.getenv("GEMINI_MODEL")



client = genai.Client(api_key=api_key)


# ==========================================
# 2. AVAILABLE TOOLS
# ==========================================

def get_weather(city: str):

    try:
        url = f"https://wttr.in/{city}?format=%C+%t"

        response = requests.get(url, timeout=10)

        if response.status_code == 200:
            return f"The weather in {city} is {response.text}."

        return "Something went wrong while fetching weather."

    except requests.RequestException as e:
        return f"Weather request failed: {e}"


def run_command(cmd: str):

    # Only allow selected safe Linux commands.
    allowed_commands = {
        "pwd",
        "ls",
        "date",
        "whoami",
        "uname"
    }

    try:
        parts = shlex.split(cmd)

        if not parts:
            return "No command provided."

        if parts[0] not in allowed_commands:
            return "Command not allowed for security reasons."

        result = subprocess.run(
            parts,
            capture_output=True,
            text=True,
            timeout=10,
            check=False
        )

        return result.stdout or result.stderr

    except Exception as e:
        return f"Command execution failed: {e}"


available_tools = {
    "get_weather": get_weather,
    "run_command": run_command
}


# ==========================================
# 3. SYSTEM PROMPT
# ==========================================

SYSTEM_PROMPT = """
You are a helpful AI Assistant specialized in resolving user queries.

You work in the following modes:

1. Start
2. Plan
3. Action
4. Observe
5. Output

For every user query:

- Carefully analyze the user's question.
- Plan the steps required to answer it.
- Select an appropriate tool if required.
- Call only the available tools.
- Wait for the tool observation.
- Use the observation to prepare the final answer.

RULES:

1. Follow the JSON output format.
2. Perform only one step at a time.
3. Do not invent tool results.
4. Use tools only when necessary.
5. Never call a tool that is not available.
6. After receiving an observation, decide the next step.
7. When the task is complete, return the final output.

OUTPUT JSON FORMAT:

For planning:
{
    "step": "plan",
    "content": "Explanation of the plan"
}

For tool execution:
{
    "step": "action",
    "function": "tool_name",
    "input": "tool input"
}

For observation:
{
    "step": "observe",
    "output": "Tool result"
}

For final response:
{
    "step": "output",
    "content": "Final answer"
}

AVAILABLE TOOLS:

1. get_weather:
   Takes a city name and returns its current weather.

2. run_command:
   Takes a permitted Linux command and returns its output.

EXAMPLE:

User Query: What is the weather in New York?

Output:
{
    "step": "plan",
    "content": "The user wants the weather information for New York."
}

Output:
{
    "step": "plan",
    "content": "I should use the get_weather tool."
}

Output:
{
    "step": "action",
    "function": "get_weather",
    "input": "New York"
}

After receiving the tool observation:

Output:
{
    "step": "output",
    "content": "The weather in New York is sunny."
}

IMPORTANT:
Return exactly one valid JSON object per response.
Do not include Markdown code fences around the JSON.
"""


# ==========================================
# 4. CONVERSATION HISTORY
# ==========================================

messages = []


# ==========================================
# 5. CONVERT MESSAGES TO GEMINI FORMAT
# ==========================================

def convert_messages(messages):

    contents = []

    for message in messages:

        role = (
            "model"
            if message["role"] == "assistant"
            else "user"
        )

        contents.append({
            "role": role,
            "parts": [
                {"text": message["content"]}
            ]
        })

    return contents


# ==========================================
# 6. GEMINI RESPONSE FUNCTION
# ==========================================

def generate_response(messages):

    contents = convert_messages(messages)

    response = client.models.generate_content(

        model="gemini-3.5-flash-lite",

        contents=contents,

        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            temperature=0.2
        )

    )

    return response.text


# ==========================================
# 7. MAIN AGENT LOOP
# ==========================================

print("\n🤖 Gemini AI Assistant Started!")
print("Type 'exit' to stop.\n")


while True:

    query = input("\n> ")

    if query.lower() in ["exit", "quit"]:
        print("Goodbye!")
        break

    messages.append({
        "role": "user",
        "content": query
    })


    while True:

        try:

            response_text = generate_response(messages)

            # Save Gemini response
            messages.append({
                "role": "assistant",
                "content": response_text
            })

            parsed_response = json.loads(response_text)

            step = parsed_response.get("step")


            # ==================================
            # PLAN
            # ==================================

            if step == "plan":

                print(f"🧠: {parsed_response.get('content')}")

                # Ask Gemini to continue its planning
                messages.append({
                    "role": "user",
                    "content": "Continue to the next step. If a tool is needed, perform the action."
                })

                continue

            # ==================================
            # ACTION
            # ==================================

            elif step == "action":

                tool_name = parsed_response.get("function")
                tool_input = parsed_response.get("input")

                print(
                    f"🛠️: Calling Tool: {tool_name} "
                    f"with input: {tool_input}"
                )

                if tool_name not in available_tools:

                    observation = "Error: Tool not available."

                else:

                    tool_function = available_tools[tool_name]

                    observation = tool_function(tool_input)

                print(f"👀: {observation}")

                # Send observation back to Gemini
                messages.append({
                    "role": "user",
                    "content": json.dumps({
                        "step": "observe",
                        "output": str(observation)
                    })
                })

                continue


            # ==================================
            # OUTPUT
            # ==================================
            elif step == "output":

                print(f"🤖: {parsed_response.get('content')}")

                # Stop processing this query
                break


            # ==================================
            # INVALID RESPONSE
            # ==================================

            else:

                print("Invalid response from Gemini.")

                messages.append({
                    "role": "user",
                    "content": "Return a valid JSON response using the required format."
                })

                continue


        except json.JSONDecodeError:

            print("Error: Gemini returned invalid JSON.")
            break

        except Exception as e:

            print(f"Error: {e}")
            break
