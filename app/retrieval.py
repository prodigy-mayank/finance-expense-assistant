import json
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from qdrant_client import QdrantClient, models
from langchain_core.documents import Document

class PolicyStore:
    """Real local Qdrant vector store with transparent lexical TF-IDF vectors.
    Does NOT claim neural semantic embeddings. No embedding API required.
    """
    def __init__(self):
        path=Path(__file__).resolve().parents[1]/'policies/demo_policy.json'
        self.docs=[Document(page_content=x['text'],metadata={'id':x['id']}) for x in json.loads(path.read_text())]
        self.vectorizer=TfidfVectorizer()
        matrix=self.vectorizer.fit_transform([d.page_content for d in self.docs]).toarray()
        self.client=QdrantClient(':memory:')
        self.client.create_collection('policies',vectors_config=models.VectorParams(size=matrix.shape[1],distance=models.Distance.COSINE))
        self.client.upsert('policies',points=[models.PointStruct(id=i,vector=v.tolist(),payload={'id':d.metadata['id'],'text':d.page_content}) for i,(v,d) in enumerate(zip(matrix,self.docs))])
    def search(self, query, k=3):
        vector=self.vectorizer.transform([query]).toarray()[0]
        if not vector.any(): return []
        hits=self.client.query_points('policies',query=vector.tolist(),limit=k).points
        return [{'id':h.payload['id'],'text':h.payload['text'],'score':round(h.score,4)} for h in hits if h.score>.05]
    def close(self): self.client.close()
