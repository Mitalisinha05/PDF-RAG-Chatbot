\# PDF RAG Chatbot



An AI-powered chatbot that allows users to interact with PDF documents and get relevant answers using \*\*Retrieval-Augmented Generation (RAG)\*\*.



\## 🚀 Project Overview



The PDF RAG Chatbot retrieves relevant information from uploaded PDF documents and uses an AI model to generate context-aware answers.



Instead of relying only on general AI knowledge, it uses document-based retrieval to answer questions from the provided content.



\## ✨ Key Features



\- PDF document processing

\- Text extraction and chunking

\- Semantic search using vector embeddings

\- Vector storage with ChromaDB

\- Retrieval-Augmented Generation (RAG)

\- AI-powered question answering using Google Gemini

\- Context-based responses from PDF content



\## 🛠️ Tech Stack



\- Python

\- Google Gemini API

\- ChromaDB

\- Sentence Transformers

\- Retrieval-Augmented Generation (RAG)

\- Vector Embeddings



\## 📁 Project Structure



```text

PDF-RAG-Chatbot/

│

├── app.py

├── .gitignore

└── README.md

```



\## ⚙️ How It Works



1\. PDF documents are processed and their text is extracted.

2\. Extracted text is divided into smaller chunks.

3\. Text chunks are converted into vector embeddings.

4\. Embeddings are stored in ChromaDB.

5\. When a user asks a question, relevant chunks are retrieved.

6\. Google Gemini uses the retrieved context to generate an answer.



\## 🔐 API Configuration



The project requires a Google Gemini API key.



Create a `.env` file in the project directory and add your API key using the environment variable name configured in `app.py`.



\*\*Important:\*\* Never upload your API key or `.env` file to GitHub.



\## 🎯 Learning Outcomes



\- Understanding Retrieval-Augmented Generation

\- Working with vector databases

\- Implementing semantic search

\- Using embeddings for document retrieval

\- Integrating LLM APIs with Python

\- Building practical AI applications



\## 👩‍💻 Author



\*\*Mitali Sinha\*\*



\- GitHub: https://github.com/Mitalisinha05

\- LinkedIn: https://www.linkedin.com/in/mitali

