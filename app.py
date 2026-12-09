import streamlit as st
import os
import cv2
import json
from PIL import Image
import chromadb
from sentence_transformers import SentenceTransformer
import torch

st.set_page_config(page_title="AI Video Search Engine", layout="wide")

st.title("🎥 Semantic Video Search Engine")
st.caption("Natural Language Temporal Video Retrieval powered by CLIP & Vector Search")

# 1. Load Model & Database
@st.cache_resource
def load_components():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer("clip-ViT-B-32", device=device)
    
    db_path = os.path.join("data", "chroma_db")
    client = chromadb.PersistentClient(path=db_path)
    collection = client.get_or_create_collection(
        name="video_frames",
        metadata={"hnsw:space": "cosine"}
    )
    return model, collection, device

model, collection, device = load_components()
st.sidebar.success(f"Compute Engine: {device.upper()} (RTX 4060 Active)")

# 2. Search Interface
query = st.text_input("Enter search query (e.g., 'a red car', 'person looking at phone', 'empty road'):")
top_k = st.slider("Number of results to retrieve:", min_value=1, max_value=5, value=3)

video_path = os.path.join("data", "videos", "sample.mp4")

if st.button("Search Scene", type="primary") and query:
    with st.spinner("Searching temporal vectors..."):
        query_vector = model.encode([query]).tolist()
        results = collection.query(
            query_embeddings=query_vector,
            n_results=top_k
        )

    st.subheader(f"Top Matches for: '{query}'")
    cols = st.columns(top_k)

    for idx, col in enumerate(cols):
        meta = results["metadatas"][0][idx]
        dist = results["distances"][0][idx]
        timestamp = meta["timestamp"]
        frame_file = meta["file_path"]

        with col:
            st.image(Image.open(frame_file), caption=f"Timestamp: {timestamp}s | Match Score: {1 - dist:.2f}")
            st.metric(label="Detected At", value=f"{int(timestamp // 60)}m {int(timestamp % 60)}s")

    # Video Player
    if os.path.exists(video_path):
        best_timestamp = results["metadatas"][0][0]["timestamp"]
        st.divider()
        st.subheader(f"▶️ Play Video from Top Match ({best_timestamp}s)")
        st.video(video_path, start_time=int(best_timestamp))