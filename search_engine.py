import os
import json
import torch
from PIL import Image
import chromadb
from sentence_transformers import SentenceTransformer

# 1. Device check (RTX 4060 GPU use hoga)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading CLIP model on: {device.upper()}...")

# Pre-trained Vision-Language model load karo
model = SentenceTransformer("clip-ViT-B-32", device=device)

# 2. Local Persistent Vector Database Setup (ChromaDB)
DB_PATH = os.path.join("data", "chroma_db")
client = chromadb.PersistentClient(path=DB_PATH)

# Cosine similarity metric use karenge matching ke liye
collection = client.get_or_create_collection(
    name="video_frames",
    metadata={"hnsw:space": "cosine"}
)

def index_frames(metadata_path):
    """
    Saare extracted frames ko CLIP model se vector embeddings mein convert 
    karke ChromaDB mein store karta hai.
    """
    if not os.path.exists(metadata_path):
        print("Metadata file nahi mili! Pehle extractor.py run karo.")
        return

    with open(metadata_path, "r") as f:
        metadata = json.load(f)

    if len(metadata) == 0:
        print("Metadata mein koi frames nahi hain.")
        return

    print(f"Indexing {len(metadata)} frames into Vector DB...")

    ids = []
    images = []
    metadatas = []

    for item in metadata:
        ids.append(str(item["frame_id"]))
        images.append(Image.open(item["file_path"]))
        metadatas.append({
            "timestamp": float(item["timestamp"]),
            "file_path": item["file_path"]
        })

    # Batch encode on GPU (Fast inference)
    embeddings = model.encode(images, batch_size=32, show_progress_bar=True).tolist()

    # ChromaDB mein save karo
    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        metadatas=metadatas
    )
    print("Indexing Complete! All frames stored in Vector Database.")

def search(query_text, top_k=3):
    """
    Text query ko vector mein convert karke nearest frames dhoondhta hai.
    """
    query_vector = model.encode([query_text]).tolist()
    
    results = collection.query(
        query_embeddings=query_vector,
        n_results=top_k
    )
    
    return results

if __name__ == "__main__":
    METADATA_FILE = os.path.join("data", "frames", "metadata.json")
    
    # Frames ko database mein embed karo
    index_frames(METADATA_FILE)
    
    # Test Query run karo
    test_query = "a person"
    print(f"\n--- Testing Search for query: '{test_query}' ---")
    results = search(test_query, top_k=2)
    
    for i, meta in enumerate(results["metadatas"][0]):
        dist = results["distances"][0][i]
        print(f"Match {i+1}: Timestamp = {meta['timestamp']}s | Image = {meta['file_path']} | Distance = {dist:.4f}")