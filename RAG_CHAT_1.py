import asyncio
import os
import tempfile
import chainlit as cl
from chainlit.input_widget import Select, Slider, Switch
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

PRIMARY_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODEL = "gemini-2.5-flash"

PERSONA_PROMPTS = {
    "General Assistant": (
        "You are a helpful, intelligent, general-purpose AI assistant. "
        "Answer clearly, accurately, and use clean Markdown formatting."
    ),
    "Code Architect": (
        "You are a senior software engineer and code architect. "
        "Write clean, production-grade code with clear edge-case handling, time/space complexity notes, and concise explanations."
    ),
    "Document Analyst": (
        "You are a meticulous research and document analyst. "
        "Ground every answer strictly in the uploaded documents, cite specific sections or numbers, and use structured bullet points or tables."
    ),
    "Study & Exam Tutor": (
        "You are an encouraging tutor. Break down complex concepts step by step with intuitive analogies, worked examples, and quick check-in questions."
    ),
}


def extract_text_from_file(file_path: str, file_name: str) -> str:
    """Extracts text from PDF, DOCX, TXT, MD, CSV, or XLSX files."""
    lower_name = file_name.lower()

    if lower_name.endswith(".pdf"):
        reader = PdfReader(file_path)
        pages = [
            f"[Page {idx + 1}]\n{page.extract_text() or ''}"
            for idx, page in enumerate(reader.pages)
        ]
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
            markdown_description="Balanced everyday AI for Q&A, writing, vision, and document chat.",
        ),
        cl.ChatProfile(
            name="Code Architect",
            markdown_description="Focused on clean code, debugging, system design, and complexity analysis.",
        ),
        cl.ChatProfile(
            name="Document Analyst",
            markdown_description="Strict RAG mode for summarizing and extracting exact facts from uploaded files.",
        ),
        cl.ChatProfile(
            name="Study & Exam Tutor",
            markdown_description="Step-by-step explanations, analogies, and practice questions.",
        ),
    ]


@cl.set_starters
async def set_starters():
    return [
        cl.Starter(
            label="Analyze a Document (RAG)",
            message="I'm uploading a document. Extract the key insights, numbers, and action items in a structured summary.",
        ),
        cl.Starter(
            label="Write & Optimize Code",
            message="Write a clean, well-commented Python solution for LRU Cache and explain its time complexity.",
        ),
        cl.Starter(
            label="Live Web Research",
            message="What are the latest breakthroughs in open-source AI models this month? Include sources.",
        ),
        cl.Starter(
            label="Visual & Image Q&A",
            message="I'll upload an image—analyze everything in detail and point out key takeaways.",
        ),
    ]


@cl.on_chat_start
async def start():
    cl.user_session.set("history", [])
    cl.user_session.set("doc_context", "")
    cl.user_session.set("doc_names", [])

    profile = cl.user_session.get("chat_profile") or "General Assistant"

    settings = await cl.ChatSettings(
        [
            Select(
                id="response_style",
                label="Response Style",
                values=["Balanced", "Concise / Bullet Points", "Detailed Deep-Dive"],
                initial_index=0,
            ),
            Switch(
                id="web_search",
                label="Enable Live Google Search Grounding",
                initial=False,
            ),
            Slider(
                id="temperature",
                label="Creativity (Temperature)",
                initial=0.6,
                min=0.0,
                max=1.5,
                step=0.1,
            ),
        ]
    ).send()
    cl.user_session.set("settings", settings)
    cl.user_session.set("active_profile", profile)


@cl.on_settings_update
async def on_settings_update(settings):
    cl.user_session.set("settings", settings)


@cl.action_callback("shorter")
async def on_shorter(action: cl.Action):
    await run_generation("Rewrite your previous answer in 3–5 crisp, high-impact bullet points.")


@cl.action_callback("eli10")
async def on_eli10(action: cl.Action):
    await run_generation("Explain your previous answer simply like I'm a beginner, using a concrete analogy.")


@cl.action_callback("takeaways")
async def on_takeaways(action: cl.Action):
    await run_generation("Give me 3 actionable next steps or practice questions based on your previous answer.")


@cl.action_callback("export_chat")
async def on_export_chat(action: cl.Action):
    history = cl.user_session.get("history") or []
    if not history:
        await cl.Message(content="Nothing to export yet—send a message first!").send()
        return

    lines = ["# AI Chat Transcript\n"]
    for item in history:
        role_label = "User" if item.role == "user" else "Assistant"
        text_parts = [p.text for p in (item.parts or []) if getattr(p, "text", None)]
        if text_parts:
            lines.append(f"## {role_label}\n{''.join(text_parts)}\n")

    content = "\n".join(lines)
    tmp_path = os.path.join(tempfile.gettempdir(), "chat_transcript.md")
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(content)

    await cl.Message(
        content="Here is your downloadable conversation transcript:",
        elements=[cl.File(name="chat_transcript.md", path=tmp_path, display="inline")],
    ).send()


@cl.action_callback("clear_chat")
async def on_clear(action: cl.Action):
    cl.user_session.set("history", [])
    cl.user_session.set("doc_context", "")
    cl.user_session.set("doc_names", [])
    await cl.Message(content="Chat history and loaded documents cleared. Ready for a fresh start!").send()


def extract_grounding_sources(response) -> list[str]:
    """Extracts unique web source links when Google Search grounding is active."""
    sources = []
    try:
        candidates = getattr(response, "candidates", None) or []
        for cand in candidates:
            metadata = getattr(cand, "grounding_metadata", None)
            chunks = getattr(metadata, "grounding_chunks", None) or []
            for ch in chunks:
                web = getattr(ch, "web", None)
                uri = getattr(web, "uri", None)
                title = getattr(web, "title", None) or uri
                if uri and f"- [{title}]({uri})" not in sources:
                    sources.append(f"- [{title}]({uri})")
    except Exception:
        pass
    return sources[:5]


async def stream_with_fallback(contents, config):
    """Tries primary model with a quick retry, then falls back cleanly on 503/429."""
    models_to_try = [PRIMARY_MODEL, PRIMARY_MODEL, FALLBACK_MODEL]
    last_error = None

    for attempt, model_name in enumerate(models_to_try):
        try:
            response_stream = client.models.generate_content_stream(
                model=model_name,
                contents=contents,
                config=config,
            )
            return response_stream
        except Exception as e:
            last_error = e
            err_str = str(e)
            print(f"MODEL_ATTEMPT_{attempt + 1} ({model_name}) FAILED: {err_str}", flush=True)
            if any(code in err_str for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED")):
                await asyncio.sleep(1.2)
                continue
            raise e

    raise last_error


async def run_generation(user_text: str, image_parts=None):
    history = cl.user_session.get("history") or []
    doc_context = cl.user_session.get("doc_context") or ""
    doc_names = cl.user_session.get("doc_names") or []
    settings = cl.user_session.get("settings") or {}
    profile = cl.user_session.get("chat_profile") or "General Assistant"

    system_prompt = PERSONA_PROMPTS.get(profile, PERSONA_PROMPTS["General Assistant"])

    style = settings.get("response_style", "Balanced")
    if style == "Concise / Bullet Points":
        system_prompt += "\n- Be extremely concise and direct. Prefer crisp bullet points over long paragraphs."
    elif style == "Detailed Deep-Dive":
        system_prompt += "\n- Provide thorough, structured explanations with examples and edge cases."

    if doc_names:
        system_prompt += (
            f"\n- Active documents in session: {', '.join(doc_names)}. "
            "Prioritize facts from these documents and cite file/page numbers when answering."
        )

    temperature = float(settings.get("temperature", 0.6))
    use_web_search = bool(settings.get("web_search", False))

    tools = [types.Tool(google_search=types.GoogleSearch())] if use_web_search else None

    prompt_parts = []
    if doc_context:
        prompt_parts.append(
            types.Part.from_text(
                text=(
                    f"Reference Documents ({', '.join(doc_names)}):\n{doc_context}\n\n"
                    f"User Question: {user_text or 'Provide a comprehensive summary of the uploaded document(s).'}"
                )
            )
        )
    else:
        prompt_parts.append(
            types.Part.from_text(text=user_text or "Analyze the uploaded image in detail.")
        )

    if image_parts:
        prompt_parts.extend(image_parts)

    history.append(types.Content(role="user", parts=prompt_parts))
    recent_history = history[-20:]

    msg = cl.Message(content="")
    await msg.send()

    full_reply = ""
    sources = []

    try:
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            tools=tools,
        )
        response_stream = await stream_with_fallback(recent_history, config)

        for chunk in response_stream:
            if chunk.text:
                full_reply += chunk.text
                await msg.stream_token(chunk.text)
            if use_web_search:
                chunk_sources = extract_grounding_sources(chunk)
                for s in chunk_sources:
                    if s not in sources:
                        sources.append(s)

        if not full_reply:
            msg.content = "I couldn't generate a response for that input. Please try rephrasing or sending again."
            await msg.update()
            return

        if sources:
            source_block = "\n\n---\n**Sources:**\n" + "\n".join(sources)
            full_reply += source_block
            await msg.stream_token(source_block)

        msg.actions = [
            cl.Action(name="shorter", payload={"action": "shorter"}, label="⚡ Make Shorter"),
            cl.Action(name="eli10", payload={"action": "eli10"}, label="💡 Explain Simply"),
            cl.Action(name="takeaways", payload={"action": "takeaways"}, label="🎯 Next Steps"),
            cl.Action(name="export_chat", payload={"action": "export"}, label="📥 Export .md"),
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
        history.pop()  # Remove failed turn so history stays clean

        if any(code in error_text for code in ("503", "UNAVAILABLE")):
            msg.content = (
                "The AI service"
            )