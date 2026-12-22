import os
import re
import hashlib
import base64
import asyncio
import tempfile

import pandas as pd
import chainlit as cl
from chainlit.input_widget import Select, Slider
from dotenv import load_dotenv

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)

# ==================================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==================================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
QDRANT_PATH = os.getenv("QDRANT_PATH", "./qdrant_db")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY missing in .env")

# ==================================================
# 2. INITIALIZE EMBEDDINGS & LOCAL QDRANT
# ==================================================

embedding_model = GoogleGenerativeAIEmbeddings(
    model=EMBEDDING_MODEL,
    google_api_key=API_KEY
)

qdrant_client = QdrantClient(path=QDRANT_PATH)

def get_llm(model_name=None, temperature=0.2):
    return ChatGoogleGenerativeAI(
        model=model_name or DEFAULT_MODEL,
        google_api_key=API_KEY,
        temperature=temperature,
        max_retries=3
    )

# ==================================================
# 3. HELPERS: TEXT, HASHING & FULL-EXTRACTION CHECK
# ==================================================

def extract_text(content):
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return str(content) if content else ""

def compute_file_hash(file_path):
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()[:16]

def is_full_extraction_query(query):
    triggers = [
        "extract all", "all details", "all important", "complete details",
        "full summary", "everything in", "entire pdf", "whole pdf",
        "entire document", "whole document", "key sections", "all clauses",
        "compare", "differences between"
    ]
    q = query.lower()
    return any(t in q for t in triggers)

def parse_page_sort_key(page_val):
    match = re.search(r"\d+", str(page_val))
    return int(match.group()) if match else 9999

# ==================================================
# 4. MULTI-FORMAT FILE LOADER & INDEXER (WITH CACHING)
# ==================================================

def load_document_chunks(file_path, file_name):
    ext = os.path.splitext(file_name)[1].lower()
    docs = []

    if ext == ".pdf":
        docs = PyPDFLoader(file_path).load()
    elif ext == ".docx":
        docs = Docx2txtLoader(file_path).load()
        for doc in docs:
            doc.metadata["page_label"] = "1"
    elif ext in (".txt", ".md"):
        docs = TextLoader(file_path, encoding="utf-8").load()
        for doc in docs:
            doc.metadata["page_label"] = "1"
    elif ext == ".csv":
        df = pd.read_csv(file_path)
        text = df.to_markdown(index=False) if len(df) <= 300 else df.to_string(index=False)
        docs = [Document(page_content=text, metadata={"source": file_name, "page_label": "Table"})]
    elif ext in (".xlsx", ".xls"):
        sheets = pd.read_excel(file_path, sheet_name=None)
        for sheet_name, df in sheets.items():
            text = df.to_markdown(index=False) if len(df) <= 300 else df.to_string(index=False)
            docs.append(Document(
                page_content=f"Sheet: {sheet_name}\n\n{text}",
                metadata={"source": file_name, "page_label": f"Sheet: {sheet_name}"}
            ))
    else:
        raise ValueError(f"Unsupported file format: {ext}")

    for doc in docs:
        doc.metadata["source"] = file_name
        if "page_label" not in doc.metadata:
            page_idx = doc.metadata.get("page", 0)
            doc.metadata["page_label"] = str(page_idx + 1) if isinstance(page_idx, int) else str(page_idx)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    return splitter.split_documents(docs)

def index_or_reuse_file(file_path, file_name):
    file_hash = compute_file_hash(file_path)
    collection_name = f"doc_{file_hash}"
    chunks = load_document_chunks(file_path, file_name)

    if qdrant_client.collection_exists(collection_name):
        vector_db = QdrantVectorStore(
            client=qdrant_client,
            collection_name=collection_name,
            embedding=embedding_model
        )
        return vector_db, collection_name, chunks, True

    sample_vector = embedding_model.embed_query("dimension check")
    qdrant_client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=len(sample_vector),
            distance=Distance.COSINE
        )
    )

    vector_db = QdrantVectorStore(
        client=qdrant_client,
        collection_name=collection_name,
        embedding=embedding_model
    )
    vector_db.add_documents(chunks)

    return vector_db, collection_name, chunks, False

# ==================================================
# 5. MULTI-DOCUMENT HYBRID RETRIEVAL
# ==================================================

def retrieve_context_multi(loaded_docs, query, k=8):
    """Retrieve across ALL loaded documents in the current chat session."""
    all_selected = []
    full_mode = is_full_extraction_query(query)
    per_doc_k = max(2, k // max(1, len(loaded_docs)))

    for doc_name, info in loaded_docs.items():
        vector_db = info["vector_db"]
        all_chunks = info["chunks"]

        if full_mode and all_chunks:
            cap = max(10, 40 // max(1, len(loaded_docs)))
            selected = all_chunks[:cap]
        else:
            vector_hits = vector_db.similarity_search(query=query, k=per_doc_k)

            query_terms = {w for w in re.findall(r"\w+", query.lower()) if len(w) > 2}
            keyword_scored = []
            for chunk in all_chunks:
                text_lower = chunk.page_content.lower()
                score = sum(1 for term in query_terms if term in text_lower)
                if score > 0:
                    keyword_scored.append((score, chunk))
            keyword_scored.sort(key=lambda x: x[0], reverse=True)
            keyword_hits = [c for _, c in keyword_scored[:3]]

            seen = set()
            selected = []
            for doc in vector_hits + keyword_hits:
                key = doc.page_content.strip()[:120]
                if key not in seen:
                    seen.add(key)
                    selected.append(doc)

        selected.sort(key=lambda d: parse_page_sort_key(d.metadata.get("page_label", "9999")))
        all_selected.extend(selected)

    if not all_selected:
        return [], "No relevant information was found.", "full_extract" if full_mode else "hybrid"

    context_parts = []
    sources = []
    for idx, result in enumerate(all_selected, start=1):
        page_label = str(result.metadata.get("page_label", result.metadata.get("page", "Unknown")))
        file_name = str(result.metadata.get("source", "Uploaded File"))
        context_parts.append(
            f"SOURCE {idx} (File: {file_name}, Page {page_label}):\n{result.page_content}"
        )
        sources.append({
            "page": page_label,
            "file": file_name,
            "content": result.page_content
        })

    return sources, "\n\n".join(context_parts), ("full_extract" if full_mode else "hybrid")

# ==================================================
# 6. SYSTEM PROMPTS (WITH ANSWER STYLE SETTING)
# ==================================================

def build_system_prompt(profile, style="Detailed Extraction", context=None):
    style_rule = {
        "Detailed Extraction": (
            "Do NOT over-summarize or skip important details. Extract every relevant key point, "
            "clause, obligation, number, date, name, definition, rule, exception, and condition."
        ),
        "Balanced": (
            "Provide a clear, well-balanced answer covering all main points with moderate detail."
        ),
        "Bullet Summary": (
            "Keep the answer concise using short, scannable bullet points while preserving key facts."
        ),
    }.get(style, "Provide a clear, well-structured answer.")

    if profile == "PDF RAG Assistant" and context:
        return f"""
You are a thorough AI assistant that answers questions using ONLY the provided document context.

RULES:
1. Use ONLY the provided document context. Do not invent or assume anything.
2. If the answer is not in the context, state clearly that it was not found in the uploaded documents.
3. {style_rule}
4. Organize the output clearly using section headings and bullet points.
5. Cite the file and page cleanly like (File.pdf, Page 3) when multiple files are present, or (Page 3) for a single file.

RETRIEVED DOCUMENT CONTEXT:

{context}
"""
    elif profile == "Code & DSA Helper":
        return (
            "You are a practical coding tutor. Give clean, beginner-friendly code "
            f"with standard variable names and clear step-by-step explanations. Style: {style_rule}"
        )
    else:
        return (
            "You are a helpful AI assistant powered by Google Gemini. "
            f"Use clean Markdown headings and bullet points. Style: {style_rule}"
        )

# ==================================================
# 7. QUICK ACTION BUTTONS BELOW EACH RESPONSE
# ==================================================

def get_response_actions():
    return [
        cl.Action(name="shorten", payload={"mode": "shorten"}, label="✂️ Shorten"),
        cl.Action(name="to_table", payload={"mode": "table"}, label="📊 Table"),
        cl.Action(name="eli5", payload={"mode": "eli5"}, label="🧒 ELI5"),
        cl.Action(name="regenerate", payload={"mode": "regenerate"}, label="🔄 Regenerate"),
        cl.Action(name="export_md", payload={"mode": "export"}, label="💾 Export .md"),
        cl.Action(name="clear_chat", payload={"mode": "clear"}, label="🗑️ Clear"),
    ]

# ==================================================
# 8. STARTERS (NO PROFILE RESET)
# ==================================================

@cl.set_starters
async def set_starters():
    return [
        cl.Starter(
            label="Extract all important details",
            message="Extract all important information, key sections, dates, numbers, and obligations from this document in a structured format.",
        ),
        cl.Starter(
            label="Compare uploaded documents",
            message="Compare all uploaded documents and list the key similarities and differences in a table.",
        ),
        cl.Starter(
            label="Write Python code",
            message="Write a clean, beginner-friendly Python function to reverse a list.",
        ),
    ]

# ==================================================
# 9. CHAINLIT CHAT START & SETTINGS GEAR PANEL
# ==================================================

@cl.on_chat_start
async def start():
    cl.user_session.set("loaded_docs", {})
    cl.user_session.set("history", [])
    cl.user_session.set("last_query", "")
    cl.user_session.set("last_answer", "")
    cl.user_session.set("active_mode", "PDF RAG Assistant")
    cl.user_session.set("settings", {
        "mode": "PDF RAG Assistant",
        "model": DEFAULT_MODEL,
        "temperature": 0.2,
        "k": 8,
        "style": "Detailed Extraction"
    })

    await cl.ChatSettings([
        Select(
            id="mode",
            label="Assistant Mode (Keeps History & PDFs)",
            values=["PDF RAG Assistant", "General Gemini Chat", "Code & DSA Helper"],
            initial_index=0,
        ),
        Select(
            id="model",
            label="Gemini Model",
            values=[DEFAULT_MODEL, "gemini-2.5-flash", "gemini-2.5-pro"],
            initial_index=0,
        ),
        Slider(
            id="temperature",
            label="Temperature (0 = Precise, 1 = Creative)",
            initial=0.2,
            min=0.0,
            max=1.0,
            step=0.1,
        ),
        Slider(
            id="k",
            label="Retrieval Depth (Chunks)",
            initial=8,
            min=3,
            max=16,
            step=1,
        ),
        Select(
            id="style",
            label="Answer Style",
            values=["Detailed Extraction", "Balanced", "Bullet Summary"],
            initial_index=0,
        ),
    ]).send()

@cl.on_settings_update
async def on_settings_update(new_settings):
    cl.user_session.set("settings", new_settings)
    cl.user_session.set("active_mode", new_settings["mode"])
    loaded_count = len(cl.user_session.get("loaded_docs") or {})
    await cl.Message(
        content=(
            f"⚙️ Switched to **{new_settings['mode']}** "
            f"(History preserved · **{loaded_count}** document(s) still loaded)\n"
            f"Model: **{new_settings['model']}** | Temp: **{new_settings['temperature']}** | Style: **{new_settings['style']}**"
        )
    ).send()

# ==================================================
# 10. ACTION BUTTON CALLBACKS
# ==================================================

@cl.action_callback("shorten")
@cl.action_callback("to_table")
@cl.action_callback("eli5")
async def transform_last_answer(action: cl.Action):
    last_answer = cl.user_session.get("last_answer") or ""
    if not last_answer:
        await cl.Message(content="No previous answer to transform yet.").send()
        return

    settings = cl.user_session.get("settings") or {}
    llm = get_llm(settings.get("model"), settings.get("temperature", 0.2))

    prompts = {
        "shorten": f"Make the following answer shorter and punchier while keeping every critical fact, name, date, and number:\n\n{last_answer}",
        "table": f"Reformat the following information into a clean, easy-to-scan Markdown table:\n\n{last_answer}",
        "eli5": f"Explain the following in very simple, beginner-friendly language:\n\n{last_answer}",
    }

    msg = cl.Message(content="", actions=get_response_actions())
    await msg.send()

    full_text = ""
    async for chunk in llm.astream([("human", prompts[action.payload["mode"]])]):
        text = extract_text(chunk.content)
        if text:
            full_text += text
            await msg.stream_token(text)

    await msg.update()
    cl.user_session.set("last_answer", full_text)

@cl.action_callback("regenerate")
async def regenerate_last(action: cl.Action):
    last_query = cl.user_session.get("last_query") or ""
    if not last_query:
        await cl.Message(content="No previous question to regenerate.").send()
        return
    await main(cl.Message(content=last_query))

@cl.action_callback("export_md")
async def export_chat(action: cl.Action):
    history = cl.user_session.get("history") or []
    if not history:
        await cl.Message(content="Nothing to export yet.").send()
        return

    md_lines = ["# Gemini AI Studio — Chat Export\n"]
    for i, turn in enumerate(history, start=1):
        md_lines.append(f"## Q{i}: {turn['user']}\n\n{turn['assistant']}\n\n---\n")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".md", mode="w", encoding="utf-8") as tmp:
        tmp.write("\n".join(md_lines))
        tmp_path = tmp.name

    await cl.Message(
        content="💾 Here is your chat export:",
        elements=[cl.File(name="chat_export.md", path=tmp_path, display="inline")]
    ).send()

@cl.action_callback("clear_chat")
async def clear_session(action: cl.Action):
    cl.user_session.set("history", [])
    cl.user_session.set("loaded_docs", {})
    cl.user_session.set("last_query", "")
    cl.user_session.set("last_answer", "")
    await cl.Message(content="🗑️ Cleared conversation history and unloaded all documents.").send()

# ==================================================
# 11. HANDLE USER MESSAGES, MULTI-FILE UPLOADS & STREAMING
# ==================================================

@cl.on_message
async def main(message: cl.Message):
    query = message.content.strip()
    active_profile = cl.user_session.get("active_mode") or "PDF RAG Assistant"
    history = cl.user_session.get("history") or []
    loaded_docs = cl.user_session.get("loaded_docs") or {}
    settings = cl.user_session.get("settings") or {}

    llm = get_llm(settings.get("model"), settings.get("temperature", 0.2))

    try:
        # Handle quick command
        if query.lower() == "/export":
            await export_chat(cl.Action(name="export_md", payload={"mode": "export"}, label="Export"))
            return

        # ------------------------------------------
        # A. HANDLE UPLOADED FILES & IMAGES
        # ------------------------------------------
        if message.elements:
            for element in message.elements:
                ext = os.path.splitext(element.name)[1].lower()

                if element.mime and element.mime.startswith("image/"):
                    with open(element.path, "rb") as img_file:
                        img_b64 = base64.b64encode(img_file.read()).decode("utf-8")

                    msg = cl.Message(content="", actions=get_response_actions())
                    await msg.send()

                    full_answer = ""
                    vision_input = [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": query or "Extract all important details and text from this image clearly."},
                            {"type": "image_url", "image_url": {"url": f"data:{element.mime};base64,{img_b64}"}}
                        ]
                    }]

                    async for chunk in llm.astream(vision_input):
                        text = extract_text(chunk.content)
                        if text:
                            full_answer += text
                            await msg.stream_token(text)

                    await msg.update()
                    history.append({"user": query or f"[Uploaded image: {element.name}]", "assistant": full_answer})
                    cl.user_session.set("history", history)
                    cl.user_session.set("last_answer", full_answer)
                    return

                elif ext in (".pdf", ".docx", ".txt", ".md", ".csv", ".xlsx", ".xls"):
                    async with cl.Step(name=f"📄 Indexing {element.name}", type="run") as step:
                        vector_db, collection_name, all_chunks, reused = await asyncio.to_thread(
                            index_or_reuse_file,
                            element.path,
                            element.name
                        )
                        loaded_docs[element.name] = {
                            "vector_db": vector_db,
                            "chunks": all_chunks,
                            "collection_name": collection_name,
                            "path": element.path,
                            "is_pdf": (ext == ".pdf"),
                        }
                        cl.user_session.set("loaded_docs", loaded_docs)
                        step.output = (
                            f"{'Loaded cached' if reused else 'Indexed'} **{element.name}** "
                            f"({len(all_chunks)} chunks). Total active files: **{len(loaded_docs)}**."
                        )

            if not query:
                file_list = ", ".join(f"**{name}**" for name in loaded_docs.keys())
                await cl.Message(
                    content=f"✅ Ready! Active documents ({len(loaded_docs)}): {file_list}\n\nAsk a question, upload another file to compare, or click **Extract all important details**."
                ).send()
                return
        if not query:
            return

        # ------------------------------------------
        # B. RETRIEVE ACROSS ALL LOADED DOCUMENTS
        # ------------------------------------------
        sources = []
        context = None

        if active_profile == "PDF RAG Assistant":
            if not loaded_docs:
                await cl.Message(
                    content="📄 Upload a **PDF, DOCX, TXT, CSV, or XLSX** using the **📎 icon** first, or switch modes in the **⚙️ gear icon**!"
                ).send()
                return

            async with cl.Step(name=f"🔍 Searching {len(loaded_docs)} document(s)", type="run") as search_step:
                search_step.input = query
                sources, context, mode = await asyncio.to_thread(
                    retrieve_context_multi, loaded_docs, query, int(settings.get("k", 8))
                )
                label = "full extraction" if mode == "full_extract" else "hybrid search"
                search_step.output = f"Retrieved {len(sources)} chunks via {label}."

        # ------------------------------------------
        # C. BUILD MESSAGES WITH MEMORY
        # ------------------------------------------
        system_prompt = build_system_prompt(active_profile, settings.get("style", "Detailed Extraction"), context)
        messages = [("system", system_prompt)]
        for turn in history[-6:]:
            messages.append(("human", turn["user"]))
            messages.append(("ai", turn["assistant"]))
        messages.append(("human", query))

        # ------------------------------------------
        # D. STREAM RESPONSE + SIDE CITATIONS + INLINE PDF
        # ------------------------------------------
        side_elements = []

        if sources:
            for doc_name, info in loaded_docs.items():
                if info["is_pdf"] and os.path.exists(info["path"]):
                    side_elements.append(
                        cl.Pdf(name=doc_name, path=info["path"], display="side")
                    )

            grouped = {}
            for s in sources:
                key = (s["file"], s["page"])
                grouped.setdefault(key, []).append(s["content"])

            for (file_name, page_label), texts in grouped.items():
                snippet_name = f"{file_name} (p.{page_label})" if len(loaded_docs) > 1 else f"Page {page_label}"
                side_elements.append(
                    cl.Text(
                        name=snippet_name,
                        content=f"**{file_name} — Page {page_label}**\n\n" + "\n\n---\n\n".join(texts),
                        display="side"
                    )
                )

        msg = cl.Message(content="", elements=side_elements, actions=get_response_actions())
        await msg.send()

        full_answer = ""
        async for chunk in llm.astream(messages):
            text = extract_text(chunk.content)
            if text:
                full_answer += text
                await msg.stream_token(text)

        if side_elements:
            source_links = " | ".join(el.name for el in side_elements)
            await msg.stream_token(f"\n\n### 📚 Sources\n{source_links} *(click any link to open in side panel)*")

        await msg.update()

        history.append({"user": query, "assistant": full_answer})
        cl.user_session.set("history", history)
        cl.user_session.set("last_query", query)
        cl.user_session.set("last_answer", full_answer)

    except Exception as error:
        await cl.Message(content=f"❌ An error occurred:\n\n{str(error)}").send()

# ==================================================
# 12. CHAT END
# ==================================================

@cl.on_chat_end
async def end():
    print("Gemini AI Studio session ended.")