# RAG-P-grade
Production-Grade Local RAG System

## 🚀 The Easiest Way to Run (Docker)
The entire system (including Ollama and the RAG app) is containerized. You do **not** need to install Python or Ollama manually if you use Docker.

### 1. Start the System
From the project root, run:
```powershell
docker-compose up -d
```
*Note: The first time you run this, it will download the base images and the `llama3.2:1b` model. This may take a few minutes.*

### 2. Enter the CLI
Once the containers are running, you can enter the interactive CLI directly:
```powershell
docker exec -it rag-app python src/cli.py
```

---

## 🛠️ Local Development (Alternative: Without Docker)
If you prefer to run the system directly on your machine:

### Prerequisites
1. Python 3.14+
2. Ollama installed and running (`ollama pull llama3.2:1b`)

### Setup
1. Create and activate a virtual environment:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   pip install -e .
   ```
3. Run the CLI:
   ```powershell
   .\venv\Scripts\ragpgrade.exe
   ```

---

## 📂 Project Features
- **Interactive CLI**: Support for `/ingest`, `/query`, and more.
- **Hybrid Search**: Combines ChromaDB (Vector) and BM25 (Keyword) search.
- **High Accuracy**: Uses a Cross-Encoder to re-rank the best results.
- **Persistent Storage**: Your documents are saved in `./chroma_db/`.

## CLI Usage
Once inside the CLI (`ragpgrade >`):
- `/ingest [path]` : Load a file (PDF/TXT) or directory.
- `/query [text]`  : Ask a question.
- `/help`          : Show the help menu.
- `/exit`          : Safely close the application.

## Troubleshooting
- **Docker Errors**: Ensure Docker Desktop is running.
- **Ollama Errors**: If running locally (non-docker), ensure `ollama list` shows the `llama3.2:1b` model.
- **CLI Missing**: If `ragpgrade.exe` is not found, run `pip install -e .` from the root.
