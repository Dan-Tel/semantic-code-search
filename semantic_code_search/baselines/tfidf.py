"""TF-IDF with the original identifier normalization and complete candidate rankings."""
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def normalize_text(text):
    return re.sub(r'([a-z0-9])([A-Z])',r'\1 \2',text).replace('_',' ').lower()


class TfidfCodeSearch:
    def __init__(self, functions):
        if not isinstance(functions,list):
            from ..parsing.typescript import extract_repository_functions
            functions=extract_repository_functions(functions)
        if not functions: raise ValueError('No candidate functions')
        self.functions=functions; self.vectorizer=TfidfVectorizer()
        self.document_vectors=self.vectorizer.fit_transform([normalize_text(p['code']) for p in functions])

    def scores(self,queries):
        return cosine_similarity(self.vectorizer.transform([normalize_text(q) for q in queries]),self.document_vectors)

    def retrieve(self,query,top_k=3):
        import numpy as np
        scores=self.scores([query])[0]
        return [{**self.functions[i],'score':float(scores[i])} for i in np.argsort(-scores,kind='stable')[:max(0,top_k)]]
