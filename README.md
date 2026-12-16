# NoteBridge

**All your knowledge, one place.**

NoteBridge is an AI-powered personal library for handwritten educational materials. It helps students digitize, edit, and organize their handwritten notes in one place.

## About the Project

Students often keep their knowledge scattered across notebooks, loose sheets, and digital files. Finding specific information can be difficult, and rewriting handwritten notes takes time.

NoteBridge aims to make studying more organized by turning handwritten materials into editable digital notes while preserving access to the original photographs.

## Features

- **Handwriting Recognition** — Convert photographs of handwritten notes into digital text using AI.
- **Editable Notes** — Review and correct recognized text.
- **Subject Organization** — Organize materials by academic subject and topic.
- **Photo Archive** — Keep original photographs alongside digital notes.
- **AI-assisted Processing** — Improve recognized text and suggest a suitable subject.

## Tech Stack

| Component | Technologies |
|---|---|
| Frontend | React, JavaScript, Vite |
| Backend | Python, FastAPI |
| AI Models | Qwen2.5-VL 7B, Qwen2.5 7B Instruct |
| AI Runtime | Ollama |
| Image Processing | Pillow |
| Data Storage | JSON files and local file storage |

## How It Works

1. Upload a photograph of handwritten notes.
2. AI recognizes the handwritten text.
3. The application processes the recognized text and suggests an academic subject.
4. Review and edit the result.
5. Save the material to your personal library.
6. Access the digital note and its original photograph later.

## Installation and Setup

### Prerequisites

Make sure you have installed:

- Python 3.12 or compatible version
- Node.js and npm
- Ollama

### 1. Clone the repository

```bash
git clone https://github.com/twesw/NoteBridge.git
cd NoteBridge
```

### 2. Set up the backend

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install Python dependencies:

```bash
pip install -r requirements.txt
```

Start the backend:

```bash
uvicorn backend.main:app --port 8002
```

The API will be available at `http://127.0.0.1:8002`.

API documentation: `http://127.0.0.1:8002/docs`.

### 3. Set up the AI models

Download the required models using Ollama:

```bash
ollama pull qwen2.5vl:7b
ollama pull qwen2.5:7b-instruct
```

Make sure Ollama is running before using AI-powered features.

### 4. Set up the frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the local address displayed by Vite, usually `http://localhost:5173`.

## Future Plans

- Semantic search across personal study materials.
- An AI study assistant based on the user's own notes.
- Personalized revision and exam preparation.
- Expanded handwriting recognition capabilities.

## Project

Developed for **Ryze Hacks 2026**.

GitHub: https://github.com/twesw/NoteBridge
