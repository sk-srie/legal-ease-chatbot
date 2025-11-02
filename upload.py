import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm

# --- 1. Load Environment Variables ---
load_dotenv()
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

if not PINECONE_API_KEY:
    raise ValueError("PINECONE_API_KEY not found in .env file. Please add it.")

# --- 2. Initialize Pinecone ---
# We use a free, serverless index.
INDEX_NAME = "constitution"  # This is the name we must use everywhere
EMBEDDING_MODEL = 'all-MiniLM-L6-v2'  # This model creates 384-dimensional vectors
MODEL_DIMENSION = 384

print("Initializing Pinecone client...")
pc = Pinecone(api_key=PINECONE_API_KEY)

# Check if the index already exists. If not, create it.
if INDEX_NAME not in pc.list_indexes().names():
    print(f"Index '{INDEX_NAME}' not found. Creating a new one...")
    pc.create_index(
        name=INDEX_NAME,
        dimension=MODEL_DIMENSION,
        metric="cosine",  # Cosine similarity is great for text
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )
    print(f"Index '{INDEX_NAME}' created successfully.")
else:
    print(f"Index '{INDEX_NAME}' already exists.")

# Connect to your index
index = pc.Index(INDEX_NAME)
print(f"\nConnected to index. Stats: {index.describe_index_stats()}")

# --- 3. Load and Chunk the PDF ---
FILE_PATH = "constitution.pdf"  # Make sure this file is in the same directory


def load_and_chunk_pdf(file_path):
    """
    Loads text from a PDF, tracks page numbers, and splits it into
    manageable chunks with metadata.
    """
    print(f"Loading and chunking PDF: {file_path}...")
    reader = PdfReader(file_path)

    # This splitter is good at keeping related text together
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,  # Max characters per chunk
        chunk_overlap=100  # Overlap between chunks
    )

    all_chunks = []
    for i, page in enumerate(reader.pages):
        page_text = page.extract_text()
        if not page_text:  # Skip empty pages
            continue

        page_number = i + 1
        chunks = text_splitter.split_text(page_text)

        # Create a list of dictionaries for each chunk
        for j, chunk_text in enumerate(chunks):
            all_chunks.append({
                "id": f"page_{page_number}_chunk_{j}",
                "text": chunk_text,
                "metadata": {"page": page_number, "source": file_path}
            })

    print(f"PDF split into {len(all_chunks)} chunks.")
    return all_chunks


pdf_chunks = load_and_chunk_pdf(FILE_PATH)

# --- 4. Initialize Embedding Model ---
print(f"Initializing embedding model: {EMBEDDING_MODEL}...")
# This model runs locally on your machine
model = SentenceTransformer(EMBEDDING_MODEL)

# --- 5. Embed and Upsert Data into Pinecone ---
print("Generating embeddings and upserting to Pinecone...")

# We'll upload in batches to be efficient
batch_size = 100

for i in tqdm(range(0, len(pdf_chunks), batch_size)):
    # Find the end of the batch
    i_end = min(i + batch_size, len(pdf_chunks))
    batch = pdf_chunks[i:i_end]

    # Get the text for embedding
    texts_to_embed = [item['text'] for item in batch]

    # Generate embeddings
    embeddings = model.encode(texts_to_embed).tolist()

    # Get metadata and IDs
    ids = [item['id'] for item in batch]

    # We must store the original text in the metadata to retrieve it later
    metadata_to_upsert = []
    for item in batch:
        metadata_to_upsert.append({
            "text": item['text'],
            "page": item['metadata']['page'],
            "source": item['metadata']['source']
        })

    # Prep for upsert
    vectors_to_upsert = list(zip(ids, embeddings, metadata_to_upsert))

    # Upsert batch
    index.upsert(vectors=vectors_to_upsert)

print("\n--- Upload Complete! ---")
print(f"Final index stats: {index.describe_index_stats()}")


# --- 6. (Optional) Run a Test Query ---
def query_index(query_text, top_k=3):
    """Queries the index with a text string."""
    print(f"\nQuerying for: '{query_text}'")

    # Create embedding for the query
    query_embedding = model.encode(query_text).tolist()

    # Query Pinecone
    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True
    )

    # Print results
    for match in results['matches']:
        print(f"  Score: {match['score']:.4f} (Page: {match['metadata']['page']})")
        print(f"  Text: \"{match['metadata']['text'][:250]}...\"\n")


# Example query
query_index(query_text="What are the fundamental rights of a citizen?")
query_index(query_text="What does the preamble say?")