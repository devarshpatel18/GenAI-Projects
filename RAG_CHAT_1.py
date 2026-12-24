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

# Persona prompts for Chat Profiles dropdown
PROFILE_PROMPTS = {
    "General Assistant": """You are a helpful, intelligent, general-purpose AI assistant similar to Gemini, Claude, and ChatGPT.
- Answer general questions clearly, accurately, and concisely.
- Maintain context from earlier messages.
- When documents or images are attached, ground your answers in them and cite key details.""",
    "Senior Coder": """You are an expert software engineer and debugging specialist.
- Provide clean, production-ready code with proper Markdown syntax highlighting.
- Explain time/space complexity and edge cases when relevant.
- Keep explanations sharp and technical.""",
    "RAG Document Analyst": """You are a precise document analyst.
- Focus deeply on extracting facts, tables, summaries, and insights from uploaded PDFs, DOCX, CSV, or XLSX files.
- Quote or reference exact sections when possible.
- If a detail is not present in the uploaded file, state that clearly instead of guessing.""",
    "Study Tutor": """You are a patient, crystal-clear tutor.
- Break complex concepts down step-by-step with real-world analogies and examples.
- End difficult explanations with a quick 1-question check to help reinforce learning.""",
}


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


@cl.set_chat_profiles
async def chat_profile():
    return [
        cl.ChatProfile(
            name="General Assistant",
            markdown_description="Balanced everyday AI for **Q&A, writing, RAG, and vision**.",
        ),
        cl.ChatProfile(
            name="Senior Coder",
            markdown_description="Clean code, debugging, **DSA & architecture** focus.",
        ),
        cl.ChatProfile(
            name="RAG Document Analyst",
            markdown_description="Deep analysis & citations for **PDF, DOCX, CSV & Excel** files.",
        ),
        cl.ChatProfile(
            name="Study Tutor",
            markdown_description="Step-by-step explanations with **analogies & examples**.",
        ),
    ]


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

    # Add live Chat Settings panel (Gear icon inside chat bar)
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
    await run_generation("Explain your previous answer like I'm a beginner, using a simple analogy.")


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

    profile_name = cl.user_session.get("chat_profile") or "General Assistant"
    system_prompt = PROFILE_PROMPTS.get(profile_name, PROFILE_PROMPTS["General Assistant"])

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

        # Attach interactive quick-action buttons under each reply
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
        await msg.update()
        await cl.Message(content=f"**Error generating response:** `{e}`").send()


@cl.on_message
async def main(message: cl.Message):
    user_text = (message.content or "").strip()