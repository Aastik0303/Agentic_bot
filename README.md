# NeuralNexus

React + FastAPI wrapper for the existing multi-agent workflow.

## Run

```bash
pip install -r requirements.txt
uvicorn app:app --reload
```

Open http://127.0.0.1:8000.

LLM keys can be set as environment variables or kept in `.streamlit/secrets.toml`
for compatibility with the old Streamlit setup.
