# 🚀 Space FAQ RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot built with Streamlit that answers questions about space exploration using a curated FAQ dataset.

## 🧠 How It Works

1. **Embeddings** — Each Q&A pair from the CSV is encoded into a vector using `sentence-transformers`
2. **FAISS Index** — All vectors are stored in a FAISS index for fast similarity search
3. **Retrieval** — When you ask a question, the top 3 most relevant chunks are retrieved
4. **Generation** — `flan-t5-small` generates a natural language answer from the retrieved context

## 📁 Project Structure

```
├── app.py                  # Main Streamlit application
├── requirements.txt        # Python dependencies
├── space_faq.csv           # Knowledge base (40 space Q&A pairs)
└── .streamlit/
    └── config.toml         # Streamlit theme & server config
```

## 🚀 Deploy on Streamlit Community Cloud

1. Fork or clone this repository to your GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in
3. Click **New app** and connect this repo
4. Set **Main file path** to `app.py`
5. Click **Deploy**

## 💻 Run Locally

```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
pip install -r requirements.txt
streamlit run app.py
```

## ⚙️ Tech Stack

| Component | Library |
|-----------|---------|
| UI | Streamlit |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Vector Search | FAISS |
| Text Generation | Hugging Face Transformers (`flan-t5-small`) |
| Data | Pandas |

## 📝 Notes

- The app uses `flan-t5-small` by default for compatibility with Streamlit Community Cloud's 1GB RAM limit.  
  To use the more powerful `flan-t5-base`, change line 26 in `app.py`:
  ```python
  name = 'google/flan-t5-base'
  ```
- Models are cached using `@st.cache_resource` so they load only once per session.
- You can replace `space_faq.csv` with any CSV that has `question` and `answer` columns to build your own domain-specific RAG chatbot.
