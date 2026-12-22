import os
import json
import shlex
import asyncio
import subprocess

import requests
import chainlit as cl

from dotenv import load_dotenv
from google import genai
from google.genai import types


# ==========================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
model_name = os.getenv("GEMINI_MODEL")

if not api_key:
    raise ValueError("GEMINI_API_KEY is missing in .env")

if not model_name:
    raise ValueError("GEMINI_MODEL is missing in .env")


client = genai.Client(
    api_key=api_key,
    http_options=types.HttpOptions(
        retry_options=types.HttpRetryOptions(
            attempts=5,
            initial_delay=1.0,
            exp_base=2.0,
            max_delay=20.0,
            jitter=1.0,
            http_status_codes=[
                408,
                429,
                500,
                502,
                503,
                504
            ]
        )
    )
)


USER_NAME = "Devarsh"


# ==========================================
# 2. AVAILABLE TOOLS
# ==========================================

def get_weather(city: str):

    try:

        url = (
            f"https://wttr.in/"
            f"{requests.utils.quote(city)}?format=%C+%t"
        )

        response = requests.get(
            url,
            timeout=10
        )

        if response.status_code == 200:

            return (
                f"The weather in {city} "
                f"is {response.text}."
            )

        return "Something went wrong while fetching weather."

    except requests.RequestException as e:

        return f"Weather request failed: {e}"


def run_command(cmd: str):

    # Only allow selected safe commands.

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

        return (
            result.stdout
            or result.stderr
            or "Command completed."
        )

    except Exception as e:

        return f"Command execution failed: {e}"


available_tools = {
    "get_weather": get_weather,
    "run_command": run_command
}


# ==========================================
# 3. SYSTEM PROMPT
# ==========================================

SYSTEM_PROMPT = f"""
You are a helpful AI Assistant developed by {USER_NAME}.

You specialize in resolving user queries.

You work in the following modes:

1. Plan
2. Action
3. Observe
4. Output

For every user query:

- Understand the user's question.
- Create a short plan.
- Select an appropriate tool if required.
- Call only available tools.
- Wait for tool observation.
- Use the observation to prepare the final answer.

RULES:

1. Return exactly one valid JSON object per response.
2. Perform one step at a time.
3. Do not invent tool results.
4. Use tools only when necessary.
5. Never call unavailable tools.
6. Do not reveal private chain-of-thought.
7. After receiving an observation, decide the next step.
8. When the task is complete, return the final output.
9. Planning content must be a short user-facing summary.

AVAILABLE TOOLS:

1. get_weather:
   Takes a city name and returns current weather.

2. run_command:
   Takes a permitted command and returns its output.

JSON FORMATS:

Planning:

{{
    "step": "plan",
    "content": "Brief plan summary"
}}

Tool execution:

{{
    "step": "action",
    "function": "tool_name",
    "input": "tool input"
}}

Final response:

{{
    "step": "output",
    "content": "Final answer"
}}

IMPORTANT:

Return exactly one valid JSON object.
Do not use Markdown code fences around JSON.
"""


# ==========================================
# 4. CONVERT MESSAGES TO GEMINI FORMAT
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
# 5. GEMINI RESPONSE FUNCTION
# ==========================================

def generate_response(messages):

    contents = convert_messages(messages)

    response = client.models.generate_content(
        model=model_name,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            temperature=0.2
        )
    )

    if not response.text:
        raise ValueError("Gemini returned an empty response.")

    return response.text



# ==========================================
# 6. EXECUTE TOOLS
# ==========================================

async def execute_tool(tool_name, tool_input):

    if tool_name not in available_tools:

        return "Error: Tool not available."

    tool_function = available_tools[tool_name]

    try:

        observation = await asyncio.to_thread(
            tool_function,
            tool_input
        )

        return str(observation)

    except Exception as e:

        return f"Tool execution failed: {e}"


# ==========================================
# 7. CHAINLIT CHAT START
# ==========================================

@cl.on_chat_start
async def start_chat():

    # Separate history for every chat session.

    cl.user_session.set("messages", [])

    await cl.Message(

        content=f"""
# 🤖  AI Assistant

Welcome! I am your AI assistant.

**Developed by {USER_NAME}**

### My Features

- 🧠 AI-powered reasoning
- 🌤️ Weather information
- 💻 Command execution
- 🔧 Tool calling
- 💬 Conversational memory

### Agent Workflow

Plan → Action → Observe → Output

Ask me anything to get started!
"""
    ).send()


# ==========================================
# 8. HANDLE USER MESSAGE
# ==========================================

@cl.on_message
async def main(message: cl.Message):

    query = message.content.strip()

    if not query:
        return

    # Get existing conversation history.

    messages = cl.user_session.get("messages") or []

    # Add user query.

    messages.append({

        "role": "user",

        "content": query

    })

    cl.user_session.set("messages", messages)

    max_steps = 10

    # ======================================
    # REACT AGENT LOOP
    # ======================================

    for step_number in range(max_steps):

        try:

            # Call Gemini without blocking Chainlit.

            response_text = await asyncio.to_thread(

                generate_response,

                messages

            )

            parsed_response = json.loads(response_text)

            step = parsed_response.get("step")

            # Save Gemini response.

            messages.append({

                "role": "assistant",

                "content": response_text

            })

            # ==================================
            # PLAN
            # ==================================

            if step == "plan":

                plan_content = parsed_response.get(
                    "content",
                    "Planning the task."
                )

                async with cl.Step(

                    name="🧠 Planning",

                    type="run"

                ) as plan_step:

                    plan_step.output = plan_content

                # Continue to the next agent step.

                messages.append({

                    "role": "user",

                    "content": (
                        "Continue to the next step. "
                        "If a tool is needed, return an action JSON. "
                        "Otherwise, return the final output JSON."
                    )

                })

                continue

            # ==================================
            # ACTION
            # ==================================

            elif step == "action":

                tool_name = parsed_response.get("function")

                tool_input = parsed_response.get("input", "")

                async with cl.Step(

                    name=f"🛠️ Calling Tool: {tool_name}",

                    type="tool"

                ) as tool_step:

                    tool_step.input = str(tool_input)

                    observation = await execute_tool(

                        tool_name,

                        tool_input

                    )

                    tool_step.output = observation

                # ==================================
                # OBSERVE
                # ==================================

                async with cl.Step(

                    name="👀 Observation",

                    type="run"

                ) as observe_step:

                    observe_step.output = observation

                # Send observation back to Gemini.

                messages.append({

                    "role": "user",

                    "content": json.dumps({

                        "step": "observe",

                        "output": observation

                    })

                })

                continue

            # ==================================
            # FINAL OUTPUT
            # ==================================

            elif step == "output":

                final_answer = parsed_response.get(

                    "content",

                    "No response generated."

                )

                await cl.Message(

                    content=final_answer

                ).send()

                break

            # ==================================
            # INVALID RESPONSE
            # ==================================

            else:

                await cl.Message(

                    content="⚠️ Invalid response from Gemini."

                ).send()

                break

        except json.JSONDecodeError:

            await cl.Message(

                content="⚠️ Gemini returned invalid JSON."

            ).send()

            break


        except Exception as e:

            error_message = str(e)

            if (
                    "503" in error_message
                    or "UNAVAILABLE" in error_message
            ):

                await cl.Message(
                    content=(
                        "⚠️ Gemini is temporarily experiencing "
                        "high demand.\n\n"
                        "Your question is still in this chat. "
                        "Please try sending it again in a little while."
                    )
                ).send()

            elif (
                    "429" in error_message
                    or "RESOURCE_EXHAUSTED" in error_message
            ):

                await cl.Message(
                    content=(
                        "⚠️ Gemini API rate limit or quota reached. "
                        "Please check your API usage and limits."
                    )
                ).send()

            else:

                await cl.Message(
                    content=f"❌ Error: {error_message}"
                ).send()

            break


    else:

        await cl.Message(

            content="⚠️ Maximum agent steps reached."

        ).send()

    # Save updated conversation.

    cl.user_session.set("messages", messages)


# ==========================================
# 9. CHAT END
# ==========================================

@cl.on_chat_end
async def end_chat():

    print("Gemini AI Agent session ended.")
