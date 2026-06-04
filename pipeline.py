import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from preprocess import preprocess

CANDIDATE_LABELS = [
    "World news international politics government war conflict",
    "Sports football soccer basketball baseball tennis athletics Olympics tournament match game",
    "Business finance economy stocks market company earnings",
    "Science technology computers software internet space research",
]

LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]

embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# embed the label descriptions once
label_embeddings = embedder.encode(CANDIDATE_LABELS, convert_to_numpy=True)
label_embeddings = label_embeddings / np.linalg.norm(
    label_embeddings, axis=1, keepdims=True
)

index = faiss.read_index("index.faiss")
with open("metadata.pkl", "rb") as f:
    metadata = pickle.load(f)


def query(text, top_k=3):
    processed = preprocess(text)
    embedding = embedder.encode([processed], convert_to_numpy=True)
    embedding_norm = embedding / np.linalg.norm(embedding)

    # classification via cosine similarity
    scores = (label_embeddings @ embedding_norm.T).flatten()
    best_idx = int(np.argmax(scores))
    category = LABEL_NAMES[best_idx]
    score = float(scores[best_idx])

    # retrieval
    distances, indices = index.search(np.array(embedding), top_k)
    similar = [metadata[i] for i in indices[0]]

    return category, score, similar
