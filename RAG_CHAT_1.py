import os
import chainlit as cl
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader
import docx2txt
import pandas as pd

# Load local .env if present (Render uses Environment Variables directly)
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("GEMINI_API_KEY is not set in environment variables.")

client = genai.Client(api_key=API_KEY)
MODEL_NAME = "gemini-3.5-flash-lite"

SYSTEM_PROMPT = """You are a helpful, intelligent, general-purpose AI assistant similar to Gemini, Claude, and ChatGPT.
- Answer general questions (coding, math, writing, debugging, concepts, everyday help) clearly and accurately.
- Maintain context from earlier messages in the conversation.
- When document text or an image is provided, ground your answers in it and cite specific details.
- Use clean Markdown formatting and proper code blocks when helpful."""


def extract_text_from_file(file_path: str, file_name: str) -> str:
    """Extracts text from PDF, DOCX, TXT, CSV, or XLSX files."""
    lower_name = file_name.lower()

    if lower_name.endswith(".pdf"):
        reader = PdfReader(file_path)
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages).strip()

    if lower_name.endswith(".docx"):
        return (docx2txt.process(file_path) or "").strip()

    if lower_name.endswith(".txt") or lower_name.endswith(".md"):
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read().strip()

    if lower_name.endswith(".csv"):
        df = pd.read_csv(file_path)
        return df.to_string(index=False)

    if lower_name.endswith(".xlsx") or lower_name.endswith(".xls"):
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
            label="Debug & Improve",
            message="Help me review and optimize my code. Ask me to paste the snippet you want checked.",
        ),
    ]


@cl.on_chat_start
async def start():
    cl.user_session.set("history", [])
    cl.user_session.set("doc_context", "")
    cl.user_session.set("doc_names", [])
    await cl.Message(
        content=(
            "Hey! I'm your **GenAI Assistant**.\n\n"
            "- **Ask me anything** (coding, math, writing, concepts) — no file needed.\n"
            "- **Upload a file** (PDF, DOCX, TXT, CSV, XLSX, or Image) anytime to chat with it.\n"
            "- Type **`/clear`** to reset the chat and uploaded files."
        )
    ).send()


@cl.on_message
async def main(message: cl.Message):
    user_text = (message.content or "").strip()

    # Reset command
    if user_text.lower() == "/clear":
        cl.user_session.set("history", [])
        cl.user_session.set("doc_context", "")
        cl.user_session.set("doc_names", [])
        await cl.Message(content="Chat history and uploaded files cleared! Start fresh anytime.").send()
        return

    history = cl.user_session.get("history") or []
    doc_context = cl.user_session.get("doc_context") or ""
    doc_names = cl.user_session.get("doc_names") or []
    image_parts = []

    # Handle any newly uploaded files
    if message.elements:
        for elem in message.elements:
            mime = (elem.mime or "").lower()
            name = elem.name or "file"
            path = elem.path

            if not path or not os.path.exists(path):
                continue

            # Image input (Vision)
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
                # Document input (PDF, DOCX, TXT, CSV, XLSX)
                try:
                    extracted = extract_text_from_file(path, name)
                    if extracted:
                        # Cap document text to keep free-tier token usage fast & safe
                        extracted = extracted[:60000]
                        doc_context += f"\n\n--- FILE: {name} ---\n{extracted}"
                        if name not in doc_names:
                            doc_names.append(name)
                except Exception as e:
                    await cl.Message(content=f"Could not read **{name}**: `{e}`").send()

        cl.user_session.set("doc_context", doc_context)
        cl.user_session.set("doc_names", doc_names)

    # Build user prompt parts
    prompt_parts = []
    if doc_context:
        prompt_parts.append(
            types.Part.from_text(
                text=f"Reference Documents ({', '.join(doc_names)}):\n{doc_context}\n\nUser Question: {user_text or 'Summarize the uploaded file.'}"
            )
        )
    else:
        prompt_parts.append(
            types.Part.from_text(text=user_text or "Describe the uploaded image.")
        )

    prompt_parts.extend(image_parts)

    # Save turn to conversation history (keep last 20 messages)
    history.append(types.Content(role="user", parts=prompt_parts))
    recent_history = history[-20:]

    # Stream response token by token
    msg = cl.Message(content="")
    await msg.send()

    full_reply = ""
    try:
        response_stream = client.models.generate_content_stream(
            model=MODEL_NAME,
            contents=recent_history,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.7,
            ),
        )
        for chunk in response_stream:
            if chunk.text:
                full_reply += chunk.text
                await msg.stream_token(chunk.text)

        await msg.update()

        history.append(
            types.Content(role="model", parts=[types.Part.from_text(text=full_reply)])
        )
        cl.user_session.set("history", history)

    except Exception as e:
        await msg.update()
        await cl.Message(content=f"**Error generating response:** `{e}`").send()