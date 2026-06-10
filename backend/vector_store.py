import math
import re
import numpy as np

def check_semantic_available():
    try:
        import faiss
        import sentence_transformers
        return True
    except ImportError:
        return False

class SimpleVectorStore:
    """
    Upgraded Vector Store.
    Tries to utilize SentenceTransformers and FAISS for dense vector search,
    but falls back gracefully to TF-IDF and Cosine-Similarity if weights cannot be downloaded or libraries are absent.
    """
    def __init__(self):
        self.documents = []  # List of dict: {"id": str, "text": str, "metadata": dict}
        self.fallback_mode = True
        self.index = None
        self._model = None
        self.dimension = 384

        if check_semantic_available():
            self.fallback_mode = False
        else:
            print("FAISS or SentenceTransformers not installed. Engaging TF-IDF index.")
            self.fallback_mode = True

        # TF-IDF Index Variables
        self.vocabulary = {}
        self.vocab_list = []
        self.idf = {}
        self.doc_vectors = []

    def _get_model(self):
        if not check_semantic_available():
            self.fallback_mode = True
            return None
        if self._model is not None:
            return self._model
        
        print("Loading SentenceTransformer...")
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer('all-MiniLM-L6-v2', trust_remote_code=True)
            print("SentenceTransformer loaded successfully.")
            return self._model
        except Exception as e:
            print(f"Error initializing SentenceTransformer (offline fallback engaged): {e}")
            self.fallback_mode = True
            return None

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r"\b[a-z0-9]{3,}\b", text.lower())

    def add_documents(self, docs: list[dict]):
        self.documents.extend(docs)
        self._rebuild_index()

    def _rebuild_index(self):
        if not self.documents:
            return

        if not self.fallback_mode:
            try:
                print("Loading FAISS Index...")
                import faiss
                model = self._get_model()
                if model is None:
                    raise ValueError("SentenceTransformer failed to load.")
                texts = [doc["text"] for doc in self.documents]
                embeddings = model.encode(texts, show_progress_bar=False)
                embeddings = np.array(embeddings).astype('float32')
                faiss.normalize_L2(embeddings)
                self.index = faiss.IndexFlatIP(self.dimension)
                self.index.add(embeddings)
                return
            except Exception as e:
                print(f"Failed to build FAISS semantic index: {e}. Defaulting to TF-IDF.")
                self.fallback_mode = True

        # Fallback TF-IDF Indexing
        all_tokens = []
        doc_tokens = []
        for doc in self.documents:
            tokens = self._tokenize(doc["text"])
            doc_tokens.append(tokens)
            all_tokens.extend(tokens)

        unique_tokens = sorted(list(set(all_tokens)))
        self.vocabulary = {token: idx for idx, token in enumerate(unique_tokens)}
        self.vocab_list = unique_tokens

        N = len(self.documents)
        df = {token: 0 for token in unique_tokens}
        for tokens in doc_tokens:
            for token in set(tokens):
                if token in df:
                    df[token] += 1

        self.idf = {}
        for token, count in df.items():
            self.idf[token] = math.log((1 + N) / (1 + count)) + 1

        self.doc_vectors = []
        vocab_size = len(self.vocabulary)
        for tokens in doc_tokens:
            vec = np.zeros(vocab_size)
            tf = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1

            for token, count in tf.items():
                if token in self.vocabulary:
                    idx = self.vocabulary[token]
                    vec[idx] = (count / len(tokens)) * self.idf[token]
            
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            self.doc_vectors.append(vec)

    def search(self, query: str, top_k: int = 2) -> list[dict]:
        if not self.documents:
            return []

        if not self.fallback_mode and self.index is not None:
            try:
                import faiss
                model = self._get_model()
                if model is None:
                    raise ValueError("SentenceTransformer failed to load.")
                query_emb = model.encode([query], show_progress_bar=False)
                query_emb = np.array(query_emb).astype('float32')
                faiss.normalize_L2(query_emb)
                similarities, indices = self.index.search(query_emb, top_k)
                
                results = []
                for score, idx in zip(similarities[0], indices[0]):
                    if idx < 0 or idx >= len(self.documents):
                        continue
                    results.append({
                        "doc": self.documents[idx],
                        "score": round(float(score), 4)
                    })
                return results
            except Exception as e:
                print(f"FAISS search failed: {e}. Running TF-IDF fallback...")

        # Fallback TF-IDF Search
        if not self.doc_vectors:
            return []

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return [{"doc": doc, "score": 0.0} for doc in self.documents[:top_k]]

        vocab_size = len(self.vocabulary)
        query_vec = np.zeros(vocab_size)
        tf = {}
        for t in query_tokens:
            tf[t] = tf.get(t, 0) + 1

        for token, count in tf.items():
            if token in self.vocabulary:
                idx = self.vocabulary[token]
                query_vec[idx] = (count / len(query_tokens)) * self.idf[token]

        norm = np.linalg.norm(query_vec)
        if norm > 0:
            query_vec = query_vec / norm
        else:
            return []

        results = []
        for idx, doc_vec in enumerate(self.doc_vectors):
            similarity = float(np.dot(query_vec, doc_vec))
            results.append({
                "doc": self.documents[idx],
                "score": round(similarity, 4)
            })

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]
