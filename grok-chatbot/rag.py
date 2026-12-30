
import os
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# Load embedding model
embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

# Create database
client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_or_create_collection(
    name="grok_knowledge"
)


def load_documents():

    folder = "documents"

    if not os.path.exists(folder):
        print("Documents folder not found!")
        return

    documents = []
    ids = []

    for filename in os.listdir(folder):

        if filename.lower().endswith(".pdf"):

            reader = PdfReader(
                os.path.join(folder, filename)
            )

            text = ""

            for page in reader.pages:
                text += page.extract_text() or ""

            # Split into chunks
            chunks = [
                text[i:i+1000]
                for i in range(0, len(text), 800)
                if text[i:i+1000].strip()
            ]

            for index, chunk in enumerate(chunks):

                documents.append(chunk)
                ids.append(f"{filename}_{index}")

    if not documents:
        print("No readable PDF text found!")
        return

    embeddings = embedding_model.encode(
        documents
    ).tolist()

    collection.upsert(
        documents=documents,
        embeddings=embeddings,
        ids=ids
    )

    print("Knowledge base updated!")


def retrieve_context(question):

    query_embedding = embedding_model.encode(
        [question]
    ).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=3
    )

    if not results["documents"] or not results["documents"][0]:
        return ""

    return "\n".join(results["documents"][0])
