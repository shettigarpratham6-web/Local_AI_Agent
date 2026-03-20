from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd

# Load STUDENT CSV
df = pd.read_csv("Data.csv")

# Embedding model
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# Vector DB location
db_location = "./chroma_student_db"
add_documents = not os.path.exists(db_location)

# Prepare documents
documents = []
ids = []

if add_documents:
    for i, row in df.iterrows():
        content = (
            f"Student ID: {row['StudentID']}, "
            f"Name: {row['Name']}, "
            f"Department: {row['Department']}, "
            f"Year: {row['Year']}, "
            f"CGPA: {row['CGPA']}, "
            f"City: {row['City']}"
        )

        document = Document(
            page_content=content,
            metadata={
                "email": row["Email"],
                "phone": row["Phone"]
            }
        )

        documents.append(document)
        ids.append(str(i))

# Create vector store
vector_store = Chroma(
    collection_name="student_records",
    persist_directory=db_location,
    embedding_function=embeddings
)

# Add documents only once
if add_documents:
    vector_store.add_documents(documents=documents, ids=ids)

# Retriever
retriever = vector_store.as_retriever(search_kwargs={"k": 5})
