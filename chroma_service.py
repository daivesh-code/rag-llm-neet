import chromadb
from chromadb.utils import embedding_functions
from config import CHROMA_DB_PATH, COLLECTION_NAME

# Create persistent client
client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

# Embedding model
embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

# Collection
collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    embedding_function=embedding_function
)

def search_colleges(query):
    results = collection.query(
        query_texts=[query],
        n_results=5
    )
    return results["documents"]