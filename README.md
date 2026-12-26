# NoteBridge

**All your knowledge, one place.**

NoteBridge is an AI-powered personal library for handwritten educational materials. It helps students digitize, edit, and organize their handwritten notes while making their knowledge easier to access with AI.

## About the Project

Students often keep their knowledge scattered across notebooks, loose sheets, and digital files. Finding specific information can be difficult, and rewriting handwritten notes takes time.

I created NoteBridge to make studying more organized by turning handwritten materials into editable digital notes while preserving access to the original photographs.

## Features

- **Handwriting Recognition** — Convert photographs of handwritten notes into digital text using AI.
- **Editable Notes** — Review and correct recognized text.
- **Subject Organization** — Organize materials by academic subject and study period.
- **Photo Archive** — Keep original photographs alongside digital notes.
- **AI-assisted Processing** — Process and improve recognized text using language models.
- **Personal AI Assistant** — An AI assistant designed to help users interact with their educational materials.

## Personal AI Assistant

During ForgeHacks, I worked on introducing a personal AI assistant based on locally running Qwen models through Ollama.

The assistant is designed to make personal study materials more accessible and help users interact with their knowledge library using natural language.

## Tech Stack

| Component | Technologies |
|---|---|
| Frontend | React, JavaScript, Vite |
| Backend | Python, FastAPI |
| Handwriting Recognition | TrOCR, Hugging Face Transformers |
| AI Models | Qwen2.5-VL 7B, Qwen2.5 7B Instruct |
| AI Runtime | Ollama |
| Image Processing | Pillow |
| Data Storage | JSON files and local file storage |

## How It Works

1. Upload a photograph of handwritten notes.
2. The OCR pipeline recognizes the handwritten text.
3. AI-assisted processing helps improve the extracted content.
4. Review and edit the recognized text.
5. Save the material under the appropriate academic subject.
6. Access digital notes and original photographs whenever needed.

## Development During ForgeHacks

NoteBridge was originally developed before ForgeHacks. During the hackathon, I continued developing the existing project and focused on two main improvements:

- **Personal AI Assistant** — Worked on integrating a personal assistant using locally running Qwen models through Ollama.
- **Improved Handwriting Recognition** — Refined the existing OCR pipeline to improve handwritten text recognition.

The original application architecture, frontend, backend, and core library functionality were developed independently before the hackathon.

## Installation and Setup

### Prerequisites

- Python 3.12+
- Node.js and npm
- Ollama

### Clone the repository

```bash
git clone https://github.com/twesw/NoteBridge.git
cd NoteBridge
```

### Backend

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Start the backend:

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8001
```

### Frontend

```bash
npm install
npm run dev
```

### AI Models

Install Ollama and download the models:

```bash
ollama pull qwen2.5:7b-instruct
ollama pull qwen2.5vl:7b
```

Make sure Ollama is running before using AI-powered features.

## Future Development

- More reliable handwriting recognition.
- Improved AI-assisted text processing.
- Smarter search across personal study materials.
- More advanced interaction with the personal knowledge library.

---

**NoteBridge — All your knowledge, one place.**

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
