
import streamlit as st
import os
import tempfile
import hashlib

from dotenv import load_dotenv
from google import genai
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb


# 1. Load environment variables
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
model_name = os.getenv("GEMINI_MODEL")

if not api_key or not model_name:
    st.error("GEMINI_API_KEY or GEMINI_MODEL missing in .env")
    st.stop()

client = genai.Client(api_key=api_key)


# 2. Connect to local ChromaDB
os.makedirs("chroma_db", exist_ok=True)

db = chromadb.PersistentClient(path="./chroma_db")

collection_name = "pdf_documents"

collection = db.get_or_create_collection(
    name=collection_name,
    metadata={"hnsw:space": "cosine"}
)


# 3. Load embedding model
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


embedding_model = load_embedding_model()


# 4. Streamlit interface
st.title("AI PDF RAG Chatbot")

st.write("Upload PDFs and ask questions from all stored documents.")

uploaded_files = st.file_uploader(
    "Upload PDF files",
    type=["pdf"],
    accept_multiple_files=True
)


# 5. Process PDFs
if uploaded_files:

    if st.button("Process PDFs"):

        for uploaded_file in uploaded_files:

            temp_path = None

            try:
                st.subheader(f"Processing: {uploaded_file.name}")

                pdf_bytes = uploaded_file.getvalue()

                # Create a unique fingerprint for this PDF
                file_hash = hashlib.sha256(pdf_bytes).hexdigest()

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf"
                ) as temp_file:

                    temp_file.write(pdf_bytes)
                    temp_path = temp_file.name

                # Upload PDF to Gemini
                with st.spinner("Uploading PDF to Gemini..."):

                    pdf_file = client.files.upload(file=temp_path)

                # Extract PDF content
                with st.spinner("Gemini is extracting PDF content..."):

                    response = client.models.generate_content(
                        model=model_name,
                        contents=[
                            pdf_file,
                            """
                            Extract the complete content of this PDF.

                            1. Extract text from every page.
                            2. Extract all tables.
                            3. Convert tables into Markdown.
                            4. Preserve rows and columns.
                            5. Include headings and page-wise content.
                            6. Do not skip information.
                            """
                        ]
                    )

                    text = response.text or ""

                if not text.strip():
                    st.warning(
                        f"No content extracted from {uploaded_file.name}"
                    )
                    continue

               # Split text into chunks
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=500,
                    chunk_overlap=50
                )

                chunks = splitter.split_text(text)

                # Display chunk details
                st.success(f"PDF divided into {len(chunks)} chunks!")

                st.subheader("PDF Chunk Details")

                for i, chunk in enumerate(chunks):

                    with st.expander(f"Chunk {i + 1}"):

                        st.write(chunk)
                        st.caption(f"Characters: {len(chunk)}")

                # Generate embeddings
                with st.spinner("Generating embeddings..."):

                    embeddings = embedding_model.encode(
                        chunks,
                        convert_to_numpy=True
                    )

                # Generate stable unique IDs
                ids = [
                    f"{file_hash}_{i}"
                    for i in range(len(chunks))
                ]

                # Save in existing ChromaDB collection
                collection.upsert(
                    ids=ids,
                    documents=chunks,
                    embeddings=embeddings.tolist(),
                    metadatas=[
                        {
                            "source": uploaded_file.name,
                            "file_hash": file_hash,
                            "chunk_number": i
                        }
                        for i in range(len(chunks))
                    ]
                )

                st.success(
                    f"{uploaded_file.name} saved successfully!"
                )

                st.write("Chunks:", len(chunks))

            except Exception as e:

                st.error(
                    f"Error processing {uploaded_file.name}: {e}"
                )

            finally:

                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

        st.success("PDF processing completed!")


# 6. Ask questions from all stored PDFs
st.divider()

st.subheader("Ask Questions from Stored PDFs")

question = st.text_input("Enter your question:")

if st.button("Generate Answer"):

    if not question.strip():

        st.warning("Please enter a question.")

    elif collection.count() == 0:

        st.warning("No PDF data found in ChromaDB.")

    else:

        try:
            # Convert question into embedding
            question_embedding = embedding_model.encode(
                [question],
                convert_to_numpy=True
            )

            # Search across all stored PDFs
            search_results = collection.query(
                query_embeddings=question_embedding.tolist(),
                n_results=min(3, collection.count())
            )

            documents = search_results["documents"][0]
            metadatas = search_results["metadatas"][0]

            context = "\n\n".join(documents)

            st.subheader("Relevant Information")

            for i, (document, metadata) in enumerate(
                zip(documents, metadatas)
            ):

                st.write("PDF:", metadata.get("source"))
                st.write("Chunk:", metadata.get("chunk_number"))
                st.write(document)
                st.divider()

            # Generate answer using Gemini
            prompt = f"""
            Answer the question using only the PDF context.

            If the answer is not available in the context,
            say that it is not available in the PDFs.

            PDF Context:
            {context}

            Question:
            {question}
            """

            response = client.models.generate_content(
                model=model_name,
                contents=prompt
            )

            st.subheader("AI Generated Answer")
            st.write(response.text)

        except Exception as e:

            st.error(f"Error: {e}")
