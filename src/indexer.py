"""
Module d'indexation AMÉLIORÉ - TF-IDF + BM25
Création d'un index inversé avec multiples modèles de pondération
"""

import json
import os
import math
import pickle
from collections import defaultdict, Counter
from preprocessor import TextPreprocessor
from tqdm import tqdm

class Indexer:
    def __init__(self, model='bm25'):
        """
        Args:
            model: 'tfidf' ou 'bm25' (BM25 recommandé)
        """
        self.preprocessor = TextPreprocessor(use_nltk=True)
        self.model = model
        self.inverted_index = defaultdict(list)
        self.documents = {}
        self.doc_lengths = {}
        self.df = {}
        self.idf = {}
        self.tf_idf = {}
        self.bm25_scores = {}
        self.N = 0
        self.avg_doc_length = 0
        
        # Paramètres BM25
        self.k1 = 1.5  # Saturation parameter
        self.b = 0.75  # Length normalization
        
        print(f"✓ Indexer initialisé avec le modèle: {model.upper()}")
    
    def load_documents(self, metadata_path="data/metadata.json"):
        """Charge les métadonnées des documents"""
        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        
        for doc in metadata:
            self.documents[doc['doc_id']] = doc
        
        self.N = len(self.documents)
        print(f"✓ {self.N} documents chargés")
    
    def build_inverted_index(self):
        """Construit l'index inversé avec barre de progression"""
        print("\n--- Construction de l'index inversé ---")
        
        with tqdm(total=len(self.documents), desc="Indexation") as pbar:
            for doc_id, doc_info in self.documents.items():
                # Lire le contenu
                with open(doc_info['filepath'], 'r', encoding='utf-8') as f:
                    content = f.read()
                
                # Prétraiter
                tokens = self.preprocessor.preprocess(content, use_stemming=True)
                
                # Fréquence des termes
                term_freq = Counter(tokens)
                
                # Longueur du document
                self.doc_lengths[doc_id] = len(tokens)
                
                # Construire l'index inversé
                for term, freq in term_freq.items():
                    self.inverted_index[term].append((doc_id, freq))
                
                pbar.update(1)
        
        # Calculer la longueur moyenne des documents
        self.avg_doc_length = sum(self.doc_lengths.values()) / len(self.doc_lengths)
        
        print(f"✓ Index créé avec {len(self.inverted_index)} termes uniques")
        print(f"✓ Longueur moyenne des documents: {self.avg_doc_length:.2f} termes")
    
    def calculate_df(self):
        """Calcule la fréquence documentaire"""
        print("\n--- Calcul des DF ---")
        for term, postings in self.inverted_index.items():
            self.df[term] = len(postings)
        print(f"✓ DF calculés pour {len(self.df)} termes")
    
    def calculate_idf(self):
        """Calcule l'IDF"""
        print("\n--- Calcul des IDF ---")
        for term, df_value in self.df.items():
            # IDF classique
            self.idf[term] = math.log((self.N - df_value + 0.5) / (df_value + 0.5) + 1)
        print(f"✓ IDF calculés")
    
    def calculate_tf_idf(self):
        """Calcule les poids TF-IDF"""
        print("\n--- Calcul des poids TF-IDF ---")
        
        for doc_id in self.documents.keys():
            self.tf_idf[doc_id] = {}
        
        with tqdm(total=len(self.inverted_index), desc="TF-IDF") as pbar:
            for term, postings in self.inverted_index.items():
                idf_value = self.idf[term]
                
                for doc_id, tf in postings:
                    # TF normalisé
                    tf_normalized = tf / self.doc_lengths[doc_id]
                    self.tf_idf[doc_id][term] = tf_normalized * idf_value
                
                pbar.update(1)
        
        print(f"✓ TF-IDF calculés")
    
    def calculate_bm25(self):
        """
        Calcule les scores BM25 (meilleur que TF-IDF)
        
        BM25(q,d) = Σ IDF(qi) * (f(qi,d) * (k1 + 1)) / (f(qi,d) + k1 * (1 - b + b * |d|/avgdl))
        """
        print("\n--- Calcul des scores BM25 ---")
        
        for doc_id in self.documents.keys():
            self.bm25_scores[doc_id] = {}
        
        with tqdm(total=len(self.inverted_index), desc="BM25") as pbar:
            for term, postings in self.inverted_index.items():
                idf_value = self.idf[term]
                
                for doc_id, tf in postings:
                    doc_length = self.doc_lengths[doc_id]
                    
                    # BM25 score
                    numerator = tf * (self.k1 + 1)
                    denominator = tf + self.k1 * (1 - self.b + self.b * (doc_length / self.avg_doc_length))
                    
                    self.bm25_scores[doc_id][term] = idf_value * (numerator / denominator)
                
                pbar.update(1)
        
        print(f"✓ BM25 scores calculés")
    
    def build_index(self, metadata_path="data/metadata.json"):
        """Pipeline complet d'indexation"""
        print("="*70)
        print("DÉBUT DE L'INDEXATION AMÉLIORÉE")
        print("="*70)
        
        self.load_documents(metadata_path)
        self.build_inverted_index()
        self.calculate_df()
        self.calculate_idf()
        
        if self.model == 'tfidf':
            self.calculate_tf_idf()
        elif self.model == 'bm25':
            self.calculate_bm25()
        else:
            # Calculer les deux
            self.calculate_tf_idf()
            self.calculate_bm25()
        
        print("\n" + "="*70)
        print("INDEXATION TERMINÉE")
        print("="*70)
        
        self.display_statistics()
    
    def display_statistics(self):
        """Affiche des statistiques détaillées"""
        print("\n--- STATISTIQUES DE L'INDEX ---")
        print(f"Nombre de documents: {self.N}")
        print(f"Nombre de termes uniques: {len(self.inverted_index)}")
        print(f"Longueur moyenne des documents: {self.avg_doc_length:.2f} termes")
        
        # Longueur min/max
        min_length = min(self.doc_lengths.values())
        max_length = max(self.doc_lengths.values())
        print(f"Longueur min/max: {min_length} / {max_length} termes")
        
        # Termes les plus fréquents
        term_freqs = {term: len(postings) for term, postings in self.inverted_index.items()}
        top_terms = sorted(term_freqs.items(), key=lambda x: x[1], reverse=True)[:10]
        
        print("\n📊 Top 10 termes les plus fréquents:")
        for i, (term, freq) in enumerate(top_terms, 1):
            print(f"   {i:2d}. {term:20s} → {freq:3d} documents ({freq/self.N*100:.1f}%)")
        
        # Termes rares
        rare_terms = sum(1 for freq in term_freqs.values() if freq == 1)
        print(f"\n💎 Termes apparaissant dans 1 seul document: {rare_terms} ({rare_terms/len(term_freqs)*100:.1f}%)")
    
    def save_index(self, output_dir="index"):
        """Sauvegarde l'index"""
        os.makedirs(output_dir, exist_ok=True)
        
        index_data = {
            'model': self.model,
            'inverted_index': dict(self.inverted_index),
            'documents': self.documents,
            'doc_lengths': self.doc_lengths,
            'df': self.df,
            'idf': self.idf,
            'tf_idf': self.tf_idf,
            'bm25_scores': self.bm25_scores,
            'N': self.N,
            'avg_doc_length': self.avg_doc_length,
            'k1': self.k1,
            'b': self.b
        }
        
        # Pickle (rapide)
        with open(os.path.join(output_dir, 'index.pkl'), 'wb') as f:
            pickle.dump(index_data, f)
        
        # JSON (inspection)
        with open(os.path.join(output_dir, 'index_stats.json'), 'w', encoding='utf-8') as f:
            stats = {
                'model': self.model,
                'num_documents': self.N,
                'num_terms': len(self.inverted_index),
                'avg_doc_length': self.avg_doc_length,
                'total_tokens': sum(self.doc_lengths.values())
            }
            json.dump(stats, f, ensure_ascii=False, indent=2)
        
        print(f"\n✓ Index sauvegardé dans {output_dir}/")
    
    def load_index(self, index_path="index/index.pkl"):
        """Charge un index existant"""
        with open(index_path, 'rb') as f:
            index_data = pickle.load(f)
        
        self.model = index_data.get('model', 'tfidf')
        self.inverted_index = defaultdict(list, index_data['inverted_index'])
        self.documents = index_data['documents']
        self.doc_lengths = index_data['doc_lengths']
        self.df = index_data['df']
        self.idf = index_data['idf']
        self.tf_idf = index_data['tf_idf']
        self.bm25_scores = index_data.get('bm25_scores', {})
        self.N = index_data['N']
        self.avg_doc_length = index_data.get('avg_doc_length', 0)
        self.k1 = index_data.get('k1', 1.5)
        self.b = index_data.get('b', 0.75)
        
        print(f"✓ Index {self.model.upper()} chargé: {self.N} documents, {len(self.inverted_index)} termes")


def main():
    """Exemple d'utilisation"""
    # Choix du modèle
    print("Quel modèle voulez-vous utiliser?")
    print("1. BM25 (recommandé)")
    print("2. TF-IDF (classique)")
    print("3. Les deux")
    
    choice = input("Votre choix (1-3): ").strip()
    
    if choice == '1':
        model = 'bm25'
    elif choice == '2':
        model = 'tfidf'
    else:
        model = 'both'
    
    indexer = Indexer(model=model)
    indexer.build_index("data/metadata.json")
    indexer.save_index("index")
    
    print("\n✓ Indexation complète terminée!")


if __name__ == "__main__":
    main()