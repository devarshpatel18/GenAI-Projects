import os
import chainlit as cl
from chainlit.input_widget import Slider, Switch
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader
import docx2txt
import pandas as pd

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("GEMINI_API_KEY is not set in environment variables.")

client = genai.Client(api_key=API_KEY)
MODEL_NAME = "gemini-3.5-flash-lite"

BASE_SYSTEM_PROMPT = """You are a helpful, intelligent, general-purpose AI assistant similar to Gemini, Claude, and ChatGPT.
- Answer general questions (coding, math, writing, debugging, concepts, everyday help) clearly and accurately.
- Maintain context from earlier messages in the conversation.
- When document text or an image is provided, ground your answers in it and cite specific details.
- Use clean Markdown formatting and proper code blocks when helpful."""


def extract_text_from_file(file_path: str, file_name: str) -> str:
    """Extracts text from PDF, DOCX, TXT, MD, CSV, or XLSX files."""
    lower_name = file_name.lower()

    if lower_name.endswith(".pdf"):
        reader = PdfReader(file_path)
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages).strip()

    if lower_name.endswith(".docx"):
        return (docx2txt.process(file_path) or "").strip()

    if lower_name.endswith((".txt", ".md")):
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read().strip()

    if lower_name.endswith(".csv"):
        df = pd.read_csv(file_path)
        return df.to_string(index=False)

    if lower_name.endswith((".xlsx", ".xls")):
        df = pd.read_excel(file_path)
        return df.to_string(index=False)

    return ""


@cl.set_starters
async def set_starters():
    return [
        cl.Starter(
            label="Write Python Code",
            message="Write a clean Python function for binary search and explain its time complexity.",
        ),
        cl.Starter(
            label="Summarize a PDF",
            message="I'm going to upload a document. Once I do, give me a clear bullet-point summary and key takeaways.",
        ),
        cl.Starter(
            label="Explain a Concept",
            message="Explain how Retrieval-Augmented Generation (RAG) works in simple terms with a real-world example.",
        ),
        cl.Starter(
            label="Debug & Optimize",
            message="Help me review and optimize my code. Ask me to paste the snippet you want checked.",
        ),
    ]


@cl.on_chat_start
async def start():
    cl.user_session.set("history", [])
    cl.user_session.set("doc_context", "")
    cl.user_session.set("doc_names", [])

    settings = await cl.ChatSettings(
        [
            Slider(
                id="temperature",
                label="Creativity (Temperature)",
                initial=0.7,
                min=0.0,
                max=1.5,
                step=0.1,
            ),
            Switch(
                id="concise_mode",
                label="Concise / Short Answers",
                initial=False,
            ),
        ]
    ).send()
    cl.user_session.set("settings", settings)


@cl.on_settings_update
async def on_settings_update(settings):
    cl.user_session.set("settings", settings)


@cl.action_callback("shorter")
async def on_shorter(action: cl.Action):
    await run_generation("Rewrite your previous answer in 3–5 short bullet points.")


@cl.action_callback("eli10")
async def on_eli10(action: cl.Action):
    await run_generation("Explain your previous answer simply like I'm a beginner, using a clear analogy.")


@cl.action_callback("clear_chat")
async def on_clear(action: cl.Action):
    cl.user_session.set("history", [])
    cl.user_session.set("doc_context", "")
    cl.user_session.set("doc_names", [])
    await cl.Message(content="Chat history and uploaded files cleared! Ready for a fresh start.").send()


async def run_generation(user_text: str, image_parts=None):
    history = cl.user_session.get("history") or []
    doc_context = cl.user_session.get("doc_context") or ""
    doc_names = cl.user_session.get("doc_names") or []
    settings = cl.user_session.get("settings") or {}

    system_prompt = BASE_SYSTEM_PROMPT
    if settings.get("concise_mode"):
        system_prompt += "\n- Be extremely concise and direct. Avoid fluff."

    temperature = float(settings.get("temperature", 0.7))

    prompt_parts = []
    if doc_context:
        prompt_parts.append(
            types.Part.from_text(
                text=(
                    f"Reference Documents ({', '.join(doc_names)}):\n{doc_context}\n\n"
                    f"User Question: {user_text or 'Summarize the uploaded file.'}"
                )
            )
        )
    else:
        prompt_parts.append(
            types.Part.from_text(text=user_text or "Describe the uploaded image.")
        )

    if image_parts:
        prompt_parts.extend(image_parts)

    history.append(types.Content(role="user", parts=prompt_parts))
    recent_history = history[-20:]

    msg = cl.Message(content="")
    await msg.send()

    full_reply = ""
    try:
        response_stream = client.models.generate_content_stream(
            model=MODEL_NAME,
            contents=recent_history,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
            ),
        )
        for chunk in response_stream:
            if chunk.text:
                full_reply += chunk.text
                await msg.stream_token(chunk.text)

        if not full_reply:
            msg.content = "No response text was returned by the model."
            await msg.update()
            return

        msg.actions = [
            cl.Action(name="shorter", payload={"action": "shorter"}, label="⚡ Make Shorter"),
            cl.Action(name="eli10", payload={"action": "eli10"}, label="💡 Explain Simply"),
            cl.Action(name="clear_chat", payload={"action": "clear"}, label="🗑️ Clear Context"),
        ]
        await msg.update()

        history.append(
            types.Content(role="model", parts=[types.Part.from_text(text=full_reply)])
        )
        cl.user_session.set("history", history)

    except Exception as e:
        error_text = str(e)
        print(f"GEMINI_ERROR: {error_text}", flush=True)

        if "503" in error_text or "UNAVAILABLE" in error_text:
            msg.content = (
                "The AI service is temporarily busy right now. "
                "Please wait a few seconds and try sending your message again."
            )
        elif "429" in error_text or "RESOURCE_EXHAUSTED" in error_text:
            msg.content = (
                "Too many requests right now. Please pause for a moment and try again."
            )
        else:
            msg.content = (
                "Sorry, I ran into a temporary issue generating a response. "
                "Please try again in a moment."
            )
        await msg.update()


@cl.on_message
async def main(message: cl.Message):
    user_text = (message.content or "").strip()

    if user_text.lower() == "/clear":
        cl.user_session.set("history", [])
        cl.user_session.set("doc_context", "")
        cl.user_session.set("doc_names", [])
        await cl.Message(content="Chat history and uploaded files cleared! Start fresh anytime.").send()
        return

    doc_context = cl.user_session.get("doc_context") or ""
    doc_names = cl.user_session.get("doc_names") or []
    image_parts = []

    if message.elements:
        for elem in message.elements:
            mime = (elem.mime or "").lower()
            name = elem.name or "file"
            path = elem.path

            if not path or not os.path.exists(path):
                continue

            if mime.startswith("image/") or name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                with open(path, "rb") as img_file:
                    img_bytes = img_file.read()
                image_parts.append(
                    types.Part.from_bytes(
                        data=img_bytes,
                        mime_type=mime if mime.startswith("image/") else "image/png",
                    )
                )
            else:
                try:
                    extracted = extract_text_from_file(path, name)
                    if extracted:
                        extracted = extracted[:60000]
                        doc_context += f"\n\n--- FILE: {name} ---\n{extracted}"
                        if name not in doc_names:
                            doc_names.append(name)
                except Exception as e:
                    await cl.Message(content=f"Could not read **{name}**: `{e}`").send()

        cl.user_session.set("doc_context", doc_context)
        cl.user_session.set("doc_names", doc_names)

    await run_generation(user_text, image_parts=image_parts)