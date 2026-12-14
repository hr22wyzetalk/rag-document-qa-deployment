
import streamlit as st
import chromadb
import pymupdf
import hashlib

from google import genai
from sentence_transformers import SentenceTransformer, CrossEncoder

# Page configuration
st.set_page_config(
    page_title="RAG Document Q&A",
    page_icon="📚",
    layout="wide"
)

st.title("📚 RAG-Based Document Q&A System")
st.write("Upload a PDF and ask questions about its contents.")

# Connect to Gemini using Streamlit Secrets
gemini_client = genai.Client(
    api_key=st.secrets["GEMINI_API_KEY"]
)

GEMINI_MODEL = "gemini-3.5-flash-lite"


# Load AI models and database
@st.cache_resource
def load_resources():
    embedding_model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    reranker = CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    client = chromadb.PersistentClient(path=".chroma")

    return embedding_model, reranker, client


# Split text into chunks
def create_chunks(text, chunk_size=500, overlap=100):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# Extract text from uploaded PDF
def extract_pdf_text(pdf_file):
    document = pymupdf.open(
        stream=pdf_file.getvalue(),
        filetype="pdf"
    )

    full_text = ""

    for page in document:
        full_text += page.get_text() + "\n"

    document.close()

    return full_text


# Generate answer using Gemini
def generate_answer(question, context):
    prompt = f"""
You are an assistant that answers questions using the uploaded document.

Use ONLY the information in the context below.
Do not use outside knowledge or make up information.

If the answer is not available in the context, say:
"I could not find this information in the document."

Context:
{context}

Question:
{question}

Answer:
"""

    response = gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )

    if not response.text:
        return "I could not generate an answer. Please try again."

    return response.text.strip()


# Main application
try:
    with st.spinner("Loading AI models..."):
        embedding_model, reranker, client = load_resources()

    st.success("AI models are ready!")

    st.subheader("1. Upload your PDF")

    uploaded_file = st.file_uploader(
        "Choose a PDF document",
        type=["pdf"]
    )

    if uploaded_file is not None:

        if st.button("Process PDF"):

            with st.spinner(
                "Extracting text and creating embeddings..."
            ):

                pdf_text = extract_pdf_text(uploaded_file)

                if not pdf_text.strip():
                    st.error("No readable text found in this PDF.")
                    st.stop()

                chunks = create_chunks(pdf_text)

                embeddings = embedding_model.encode(chunks)

                file_hash = hashlib.sha256(
                    uploaded_file.getvalue()
                ).hexdigest()[:12]

                collection_name = "doc_" + file_hash

                try:
                    client.delete_collection(collection_name)
                except Exception:
                    pass

                collection = client.create_collection(
                    name=collection_name
                )

                collection.add(
                    ids=[f"chunk_{i}" for i in range(len(chunks))],
                    documents=chunks,
                    embeddings=embeddings.tolist()
                )

                st.session_state["collection_name"] = collection_name
                st.session_state["file_name"] = uploaded_file.name

            st.success(
                f"PDF processed successfully! {len(chunks)} chunks created."
            )

    # Question and answer section
    if "collection_name" in st.session_state:

        st.divider()
        st.subheader("2. Ask questions about your PDF")

        st.caption(
            f"Currently loaded document: {st.session_state['file_name']}"
        )

        question = st.text_input(
            "Enter your question:",
            placeholder="Example: What is this document about?"
        )

        if st.button("Get Answer"):

            if not question.strip():
                st.warning("Please enter a question.")

            else:
                with st.spinner(
                    "Searching the document and generating an answer..."
                ):

                    collection = client.get_collection(
                        st.session_state["collection_name"]
                    )

                    question_embedding = embedding_model.encode(
                        [question]
                    )

                    results = collection.query(
                        query_embeddings=question_embedding.tolist(),
                        n_results=min(3, collection.count())
                    )

                    documents = results["documents"][0]

                    pairs = [
                        [question, document]
                        for document in documents
                    ]

                    scores = reranker.predict(pairs)

                    ranked_results = sorted(
                        zip(scores, documents),
                        key=lambda x: x[0],
                        reverse=True
                    )

                    context = "\n\n".join(
                        document
                        for score, document in ranked_results[:2]
                    )

                    answer = generate_answer(question, context)

                st.subheader("Answer")
                st.write(answer)

                # Display retrieved source text
                with st.expander("View retrieved source text"):
                    for i, (score, document) in enumerate(
                        ranked_results[:2], start=1
                    ):
                        st.markdown(f"**Source {i}**")
                        st.write(document)
                        st.divider()

except Exception as e:
    st.error(f"Something went wrong: {e}")
