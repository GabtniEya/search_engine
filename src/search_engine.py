"""
Moteur de recherche AMÉLIORÉ
BM25, snippets intelligents, highlighting, cache
"""

import math
import time
import re
from collections import Counter
from preprocessor import TextPreprocessor
from indexer import Indexer


class SearchEngine:
    def __init__(self, index_path="index/index.pkl"):
        self.indexer = Indexer()
        self.indexer.load_index(index_path)
        self.preprocessor = TextPreprocessor(use_nltk=True)
        self.cache = {}
        self.search_history = []

    # ================= SIMILARITÉS =================

    def calculate_cosine_similarity(self, query_vector, doc_vector):
        dot_product = sum(
            query_vector.get(term, 0) * doc_vector.get(term, 0)
            for term in set(query_vector) | set(doc_vector)
        )

        query_norm = math.sqrt(sum(w ** 2 for w in query_vector.values()))
        doc_norm = math.sqrt(sum(w ** 2 for w in doc_vector.values()))

        if query_norm == 0 or doc_norm == 0:
            return 0.0

        return dot_product / (query_norm * doc_norm)

    def calculate_bm25_score(self, query_terms, doc_id):
        score = 0.0
        for term in query_terms:
            if term in self.indexer.bm25_scores.get(doc_id, {}):
                score += self.indexer.bm25_scores[doc_id][term]
        return score

    # ================= TRAITEMENT REQUÊTE =================

    def process_query(self, query_text):
        query_terms = self.preprocessor.preprocess_query(
            query_text, use_stemming=True
        )

        if self.indexer.model == "bm25":
            return query_terms

        term_freq = Counter(query_terms)
        query_vector = {}

        for term, tf in term_freq.items():
            if term in self.indexer.idf:
                query_vector[term] = (tf / len(query_terms)) * self.indexer.idf[term]

        return query_vector

    # ================= SNIPPETS =================

    def extract_snippet(self, content, query_text, snippet_length=200):
        query_terms = self.preprocessor.preprocess_query(
            query_text, use_stemming=False
        )

        if not query_terms:
            return content[:snippet_length] + "..."

        content_lower = content.lower()
        best_position = len(content)

        for term in query_terms:
            pos = content_lower.find(term.lower())
            if pos != -1 and pos < best_position:
                best_position = pos

        if best_position == len(content):
            return content[:snippet_length] + "..."

        start = max(0, best_position - snippet_length // 2)
        end = min(len(content), start + snippet_length)

        snippet = content[start:end]
        if start > 0:
            snippet = "..." + snippet
        if end < len(content):
            snippet += "..."

        return snippet

    def highlight_terms(self, text, query_text):
        query_terms = self.preprocessor.preprocess_query(
            query_text, use_stemming=False
        )

        for term in query_terms:
            pattern = re.compile(re.escape(term), re.IGNORECASE)
            text = pattern.sub(f"**{term.upper()}**", text)

        return text

    # ================= RECHERCHE =================

    def search(self, query_text, top_k=10, use_cache=True):
        cache_key = f"{query_text}_{top_k}"
        if use_cache and cache_key in self.cache:
            return self.cache[cache_key]

        start_time = time.time()
        query_data = self.process_query(query_text)

        if not query_data:
            return [], 0.0, []

        scores = {}

        if self.indexer.model == "bm25":
            for doc_id in self.indexer.documents:
                score = self.calculate_bm25_score(query_data, doc_id)
                if score > 0:
                    scores[doc_id] = score
        else:
            for doc_id, doc_vector in self.indexer.tf_idf.items():
                score = self.calculate_cosine_similarity(query_data, doc_vector)
                if score > 0:
                    scores[doc_id] = score

        ranked_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        results = []

        for doc_id, score in ranked_docs[:top_k]:
            doc_info = self.indexer.documents[doc_id]
            try:
                with open(doc_info["filepath"], "r", encoding="utf-8") as f:
                    content = f.read()
                snippet = self.extract_snippet(content, query_text)
                highlighted = self.highlight_terms(snippet, query_text)
            except:
                highlighted = "Extrait non disponible"

            results.append({
                "doc_id": doc_id,
                "score": score,
                "metadata": doc_info,
                "highlighted_snippet": highlighted
            })

        search_time = time.time() - start_time
        self.cache[cache_key] = (results, search_time, query_data)

        self.search_history.append({
            "query": query_text,
            "num_results": len(results),
            "time": search_time
        })

        return results, search_time, query_data

    # ================= COMPARAISON =================

    def search_comparison(self, query_text, top_k=10):
        """
        Compare BM25 et TF-IDF pour une même requête
        """
        print("\n" + "=" * 70)
        print(f"⚖️ COMPARAISON DES MODÈLES : \"{query_text}\"")
        print("=" * 70)

        original_model = self.indexer.model

        self.indexer.model = "bm25"
        start = time.time()
        bm25_results, _, _ = self.search(query_text, top_k, use_cache=False)
        bm25_time = time.time() - start

        self.indexer.model = "tfidf"
        start = time.time()
        tfidf_results, _, _ = self.search(query_text, top_k, use_cache=False)
        tfidf_time = time.time() - start

        self.indexer.model = original_model

        print(f"\n⏱ BM25   : {bm25_time:.4f}s")
        print(f"⏱ TF-IDF : {tfidf_time:.4f}s")

        print("\n🏆 BM25 TOP 5")
        for i, r in enumerate(bm25_results[:5], 1):
            print(f"{i}. {r['metadata']['title']} ({r['score']:.4f})")

        print("\n🏆 TF-IDF TOP 5")
        for i, r in enumerate(tfidf_results[:5], 1):
            print(f"{i}. {r['metadata']['title']} ({r['score']:.4f})")

        return {
            "bm25": {"results": bm25_results, "time": bm25_time},
            "tfidf": {"results": tfidf_results, "time": tfidf_time}
        }


# ================= MAIN =================

def main():
    engine = SearchEngine("index/index.pkl")
    engine.interactive_search()


if __name__ == "__main__":
    main()
