import faiss
import pickle
import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from preprocess import preprocess

print("Loading dataset...")
ds = load_dataset("fancyzhx/ag_news", split="train[:5000]")

# بنویس
texts = [str(item['text']) for item in ds]  # type: ignore
labels = [int(item['label']) for item in ds]  # type: ignore


print("Preprocessing...")
processed_texts = [preprocess(t) for t in texts]

print("Encoding...")
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
embeddings = model.encode(processed_texts, show_progress_bar=True, batch_size=64)

print("Building FAISS index...")
dim = embeddings.shape[1]
index = faiss.IndexFlatL2(dim)
index.add(np.array(embeddings))

faiss.write_index(index, "index.faiss")

metadata = [{"text": texts[i], "label": labels[i]} for i in range(len(texts))]
with open("metadata.pkl", "wb") as f:
    pickle.dump(metadata, f)

print("Done!")
