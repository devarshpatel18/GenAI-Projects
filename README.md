# GenAI Assistant (RAG, Vision & General Chat)

A full-stack, general-purpose **GenAI Assistant** built with **Chainlit** and **Google Gemini (`gemini-3.5-flash-lite`)**, deployed live on **Render**. Designed to feel like modern AI assistants (ChatGPT, Claude, Gemini) while seamlessly switching into **RAG (Retrieval-Augmented Generation)** and **Vision** mode whenever you upload a file or image.

**Live Demo:** [genai-projects.onrender.com](https://genai-projects.onrender.com/)

---

## Features

- **General AI Chat:** Ask coding, math, writing, debugging, or conceptual questions with no file upload required.
- **Multi-Format RAG:** Upload and chat directly with **PDF, DOCX, TXT, Markdown, CSV, and Excel (`.xlsx`/`.xls`)** files.
- **Multimodal Vision:** Attach images (`.png`, `.jpg`, `.jpeg`, `.webp`) to analyze, describe, or extract insights.
- **Conversation Memory:** Maintains multi-turn context across your chat session (with a `/clear` command to reset).
- **Live Streaming Responses:** Token-by-token streaming for fast, responsive replies.
- **Interactive UI/UX:** Dark-mode layout with custom CSS, clickable prompt starters, live **Creativity (Temperature)** & **Concise Mode** settings, and quick-action buttons (**Make Shorter**, **Explain Simply**, **Clear Context**).

---

## Tech Stack

- **Backend & LLM:** Python 3.12, Google GenAI SDK (`gemini-3.5-flash-lite`)
- **Frontend / Framework:** Chainlit 2.x + custom CSS (`/public/stylesheet.css`)
- **Document Parsing:** `pypdf`, `docx2txt`, `pandas`
- **Deployment:** Render (with automated CI/CD from GitHub)

---

## Project Structure

```text
GenAI-Projects/
├── .chainlit/
│   └── config.toml        # UI title, theme, file upload & feature settings
├── public/
│   └── stylesheet.css     # Custom dark theme & styling
├── RAG_CHAT_1.py          # Main Chainlit app (chat, RAG, vision, streaming)
├── requirements.txt       # Python dependencies
└── README.md
