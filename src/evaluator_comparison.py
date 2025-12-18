"""
Module d'évaluation avec COMPARAISON TF-IDF vs BM25
"""

import json
import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from collections import defaultdict
import pandas as pd

class EvaluatorComparison:
    def __init__(self, engine_comparison):
        """
        Args:
            engine_comparison: Instance de SearchEngineComparison
        """
        self.engine = engine_comparison
        self.results_bm25 = []
        self.results_tfidf = []
        self.summary_bm25 = {}
        self.summary_tfidf = {}
        self.comparison = {}
    
    def load_ground_truth(self, filepath):
        """Charge le fichier ground_truth.csv"""
        ground_truth = defaultdict(list)
        
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    query_id = row['query_id']
                    query_text = row['query_text']
                    relevant_docs = row['relevant_docs'].split(';')
                    
                    ground_truth[query_id] = {
                        'query_text': query_text,
                        'relevant_docs': [doc.strip() for doc in relevant_docs]
                    }
            
            print(f"✓ {len(ground_truth)} requêtes chargées depuis {filepath}")
            return ground_truth
        
        except FileNotFoundError:
            print(f"✗ Fichier {filepath} non trouvé")
            return {}
        except Exception as e:
            print(f"✗ Erreur lors du chargement: {e}")
            return {}
    
    def precision_at_k(self, retrieved_docs, relevant_docs, k):
        """Calcule la précision@k"""
        if k == 0:
            return 0.0
        
        retrieved_k = retrieved_docs[:k]
        relevant_retrieved = len([doc for doc in retrieved_k if doc in relevant_docs])
        
        return relevant_retrieved / min(k, len(retrieved_k)) if retrieved_k else 0.0
    
    def recall_at_k(self, retrieved_docs, relevant_docs, k):
        """Calcule le rappel@k"""
        if len(relevant_docs) == 0:
            return 0.0
        
        retrieved_k = retrieved_docs[:k]
        relevant_retrieved = len([doc for doc in retrieved_k if doc in relevant_docs])
        
        return relevant_retrieved / len(relevant_docs)
    
    def f_measure(self, precision, recall, beta=1):
        """Calcule la F-mesure"""
        if precision + recall == 0:
            return 0.0
        
        return ((1 + beta**2) * precision * recall) / (beta**2 * precision + recall)
    
    def average_precision(self, retrieved_docs, relevant_docs, k=10):
        """Calcule l'Average Precision"""
        if len(relevant_docs) == 0:
            return 0.0
        
        retrieved_k = retrieved_docs[:k]
        precisions = []
        
        for i, doc in enumerate(retrieved_k, 1):
            if doc in relevant_docs:
                precisions.append(self.precision_at_k(retrieved_docs, relevant_docs, i))
        
        return sum(precisions) / len(relevant_docs) if precisions else 0.0
    
    def evaluate_query_with_model(self, query_text, relevant_docs, model='bm25', k=10):
        """Évalue une requête avec un modèle spécifique"""
        results, search_time = self.engine.search_with_model(query_text, model, k)
        
        retrieved_docs = [r['doc_id'] for r in results]
        
        precision = self.precision_at_k(retrieved_docs, relevant_docs, k)
        recall = self.recall_at_k(retrieved_docs, relevant_docs, k)
        f_measure = self.f_measure(precision, recall)
        avg_precision = self.average_precision(retrieved_docs, relevant_docs, k)
        
        return {
            'precision': precision,
            'recall': recall,
            'f_measure': f_measure,
            'average_precision': avg_precision,
            'search_time': search_time
        }
    
    def evaluate_all_comparison(self, ground_truth_path, k=10):
        """Évalue toutes les requêtes avec LES DEUX modèles"""
        print("\n" + "="*70)
        print("ÉVALUATION COMPARATIVE: TF-IDF vs BM25")
        print("="*70 + "\n")
        
        ground_truth = self.load_ground_truth(ground_truth_path)
        
        if not ground_truth:
            print("✗ Aucune requête à évaluer")
            return {}, {}, {}
        
        # Métriques pour chaque modèle
        precisions_bm25, recalls_bm25, f_measures_bm25, ap_bm25 = [], [], [], []
        precisions_tfidf, recalls_tfidf, f_measures_tfidf, ap_tfidf = [], [], [], []
        
        for query_id, data in ground_truth.items():
            query_text = data['query_text']
            relevant_docs = data['relevant_docs']
            
            print(f"\n📊 Requête {query_id}: '{query_text}'")
            
            # Évaluer avec BM25
            print("   🤖 BM25...", end=" ")
            metrics_bm25 = self.evaluate_query_with_model(query_text, relevant_docs, 'bm25', k)
            print(f"P={metrics_bm25['precision']:.3f}, R={metrics_bm25['recall']:.3f}, F={metrics_bm25['f_measure']:.3f}")
            
            # Évaluer avec TF-IDF
            print("   📐 TF-IDF...", end=" ")
            metrics_tfidf = self.evaluate_query_with_model(query_text, relevant_docs, 'tfidf', k)
            print(f"P={metrics_tfidf['precision']:.3f}, R={metrics_tfidf['recall']:.3f}, F={metrics_tfidf['f_measure']:.3f}")
            
            # Comparer
            if metrics_bm25['f_measure'] > metrics_tfidf['f_measure']:
                print("   ✅ BM25 meilleur")
            elif metrics_tfidf['f_measure'] > metrics_bm25['f_measure']:
                print("   ✅ TF-IDF meilleur")
            else:
                print("   ⚖️  Égalité")
            
            # Stocker résultats BM25
            self.results_bm25.append({
                'query_id': query_id,
                'query': query_text,
                'model': 'BM25',
                **metrics_bm25
            })
            
            # Stocker résultats TF-IDF
            self.results_tfidf.append({
                'query_id': query_id,
                'query': query_text,
                'model': 'TF-IDF',
                **metrics_tfidf
            })
            
            # Accumuler métriques
            precisions_bm25.append(metrics_bm25['precision'])
            recalls_bm25.append(metrics_bm25['recall'])
            f_measures_bm25.append(metrics_bm25['f_measure'])
            ap_bm25.append(metrics_bm25['average_precision'])
            
            precisions_tfidf.append(metrics_tfidf['precision'])
            recalls_tfidf.append(metrics_tfidf['recall'])
            f_measures_tfidf.append(metrics_tfidf['f_measure'])
            ap_tfidf.append(metrics_tfidf['average_precision'])
        
        # Calculer les résumés
        self.summary_bm25 = {
            'model': 'BM25',
            'avg_precision': np.mean(precisions_bm25),
            'avg_recall': np.mean(recalls_bm25),
            'avg_f_measure': np.mean(f_measures_bm25),
            'MAP': np.mean(ap_bm25),
            'num_queries': len(ground_truth)
        }
        
        self.summary_tfidf = {
            'model': 'TF-IDF',
            'avg_precision': np.mean(precisions_tfidf),
            'avg_recall': np.mean(recalls_tfidf),
            'avg_f_measure': np.mean(f_measures_tfidf),
            'MAP': np.mean(ap_tfidf),
            'num_queries': len(ground_truth)
        }
        
        # Calculer la comparaison
        self.comparison = {
            'bm25_wins': sum(1 for i in range(len(f_measures_bm25)) if f_measures_bm25[i] > f_measures_tfidf[i]),
            'tfidf_wins': sum(1 for i in range(len(f_measures_tfidf)) if f_measures_tfidf[i] > f_measures_bm25[i]),
            'ties': sum(1 for i in range(len(f_measures_bm25)) if f_measures_bm25[i] == f_measures_tfidf[i]),
            'precision_diff': self.summary_bm25['avg_precision'] - self.summary_tfidf['avg_precision'],
            'recall_diff': self.summary_bm25['avg_recall'] - self.summary_tfidf['avg_recall'],
            'f_measure_diff': self.summary_bm25['avg_f_measure'] - self.summary_tfidf['avg_f_measure'],
            'map_diff': self.summary_bm25['MAP'] - self.summary_tfidf['MAP']
        }
        
        self.print_comparison_summary()
        
        return self.summary_bm25, self.summary_tfidf, self.comparison
    
    def print_comparison_summary(self):
        """Affiche le résumé de la comparaison"""
        print("\n" + "="*70)
        print("RÉSUMÉ DE LA COMPARAISON")
        print("="*70)
        
        print(f"\n🤖 BM25:")
        print(f"   Précision: {self.summary_bm25['avg_precision']:.4f}")
        print(f"   Rappel:    {self.summary_bm25['avg_recall']:.4f}")
        print(f"   F-mesure:  {self.summary_bm25['avg_f_measure']:.4f}")
        print(f"   MAP:       {self.summary_bm25['MAP']:.4f}")
        
        print(f"\n📐 TF-IDF:")
        print(f"   Précision: {self.summary_tfidf['avg_precision']:.4f}")
        print(f"   Rappel:    {self.summary_tfidf['avg_recall']:.4f}")
        print(f"   F-mesure:  {self.summary_tfidf['avg_f_measure']:.4f}")
        print(f"   MAP:       {self.summary_tfidf['MAP']:.4f}")
        
        print(f"\n📊 COMPARAISON:")
        print(f"   BM25 meilleur:  {self.comparison['bm25_wins']} fois")
        print(f"   TF-IDF meilleur: {self.comparison['tfidf_wins']} fois")
        print(f"   Égalité:        {self.comparison['ties']} fois")
        
        print(f"\n🔍 DIFFÉRENCES (BM25 - TF-IDF):")
        print(f"   Précision: {self.comparison['precision_diff']:+.4f}")
        print(f"   Rappel:    {self.comparison['recall_diff']:+.4f}")
        print(f"   F-mesure:  {self.comparison['f_measure_diff']:+.4f}")
        print(f"   MAP:       {self.comparison['map_diff']:+.4f}")
        
        # Déterminer le gagnant
        if self.comparison['f_measure_diff'] > 0.01:
            print(f"\n🏆 GAGNANT: BM25 (+{self.comparison['f_measure_diff']:.4f} F-mesure)")
        elif self.comparison['f_measure_diff'] < -0.01:
            print(f"\n🏆 GAGNANT: TF-IDF (+{-self.comparison['f_measure_diff']:.4f} F-mesure)")
        else:
            print(f"\n⚖️  RÉSULTAT: Performance équivalente")
        
        print("="*70 + "\n")
    
    def save_comparison_results(self, output_dir="tests"):
        """Sauvegarde les résultats de comparaison"""
        os.makedirs(output_dir, exist_ok=True)
        
        results_path = os.path.join(output_dir, 'comparison_results.json')
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump({
                'bm25': {
                    'summary': self.summary_bm25,
                    'queries': self.results_bm25
                },
                'tfidf': {
                    'summary': self.summary_tfidf,
                    'queries': self.results_tfidf
                },
                'comparison': self.comparison
            }, f, ensure_ascii=False, indent=2)
        
        print(f"✓ Résultats de comparaison sauvegardés: {results_path}")
    
    def generate_comparison_charts(self, output_dir="tests"):
        """Génère les graphiques de comparaison"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Créer une figure avec plusieurs sous-graphiques
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # Graphique 1: Comparaison des moyennes
        metrics = ['Précision', 'Rappel', 'F-mesure', 'MAP']
        bm25_values = [
            self.summary_bm25['avg_precision'],
            self.summary_bm25['avg_recall'],
            self.summary_bm25['avg_f_measure'],
            self.summary_bm25['MAP']
        ]
        tfidf_values = [
            self.summary_tfidf['avg_precision'],
            self.summary_tfidf['avg_recall'],
            self.summary_tfidf['avg_f_measure'],
            self.summary_tfidf['MAP']
        ]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        bars1 = ax1.bar(x - width/2, bm25_values, width, label='BM25', color='#2196F3')
        bars2 = ax1.bar(x + width/2, tfidf_values, width, label='TF-IDF', color='#FF9800')
        
        ax1.set_ylabel('Score')
        ax1.set_title('Comparaison des Métriques Moyennes', fontweight='bold', fontsize=14)
        ax1.set_xticks(x)
        ax1.set_xticklabels(metrics)
        ax1.legend()
        ax1.grid(True, axis='y', alpha=0.3)
        ax1.set_ylim(0, 1)
        
        # Ajouter les valeurs sur les barres
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.3f}',
                        ha='center', va='bottom', fontsize=9)
        
        # Graphique 2: F-mesure par requête
        df_bm25 = pd.DataFrame(self.results_bm25)
        df_tfidf = pd.DataFrame(self.results_tfidf)
        
        x_queries = range(len(df_bm25))
        ax2.plot(x_queries, df_bm25['f_measure'], marker='o', label='BM25', linewidth=2, markersize=8, color='#2196F3')
        ax2.plot(x_queries, df_tfidf['f_measure'], marker='s', label='TF-IDF', linewidth=2, markersize=8, color='#FF9800')
        
        ax2.set_xlabel('Requête')
        ax2.set_ylabel('F-mesure')
        ax2.set_title('F-mesure par Requête', fontweight='bold', fontsize=14)
        ax2.set_xticks(x_queries)
        ax2.set_xticklabels([f"Q{r}" for r in df_bm25['query_id']])
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(0, 1)
        
        # Graphique 3: Précision-Rappel
        ax3.scatter(df_bm25['recall'], df_bm25['precision'], s=100, alpha=0.6, label='BM25', color='#2196F3')
        ax3.scatter(df_tfidf['recall'], df_tfidf['precision'], s=100, alpha=0.6, label='TF-IDF', color='#FF9800', marker='s')
        
        ax3.set_xlabel('Rappel')
        ax3.set_ylabel('Précision')
        ax3.set_title('Courbe Précision-Rappel', fontweight='bold', fontsize=14)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        ax3.set_xlim(-0.05, 1.05)
        ax3.set_ylim(-0.05, 1.05)
        
        # Graphique 4: Statistiques de victoires
        labels = ['BM25 meilleur', 'TF-IDF meilleur', 'Égalité']
        sizes = [self.comparison['bm25_wins'], self.comparison['tfidf_wins'], self.comparison['ties']]
        colors = ['#2196F3', '#FF9800', '#4CAF50']
        
        ax4.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        ax4.set_title('Répartition des Victoires', fontweight='bold', fontsize=14)
        
        plt.tight_layout()
        
        # Sauvegarder
        comparison_path = os.path.join(output_dir, 'comparison_charts.png')
        plt.savefig(comparison_path, dpi=300, bbox_inches='tight')
        print(f"✓ Graphiques de comparaison sauvegardés: {comparison_path}")
        
        plt.close()


def main():
    """Exemple d'utilisation"""
    import sys
    sys.path.append('src')
    
    try:
        from search_engine_comparison import SearchEngineComparison
    except ImportError:
        print("✗ search_engine_comparison.py non trouvé")
        return
    
    if not os.path.exists("index/index.pkl"):
        print("✗ Index non trouvé")
        return
    
    # Charger le moteur
    engine = SearchEngineComparison("index/index.pkl")
    
    # Créer l'évaluateur
    evaluator = EvaluatorComparison(engine)
    
    # Évaluer
    ground_truth_path = "tests/ground_truth.csv"
    
    if not os.path.exists(ground_truth_path):
        print(f"✗ {ground_truth_path} non trouvé")
        return
    
    summary_bm25, summary_tfidf, comparison = evaluator.evaluate_all_comparison(ground_truth_path, k=10)
    
    # Générer les fichiers
    print("\n" + "="*70)
    print("GÉNÉRATION DES FICHIERS")
    print("="*70 + "\n")
    
    evaluator.save_comparison_results("tests")
    evaluator.generate_comparison_charts("tests")
    
    print("\n✅ Évaluation comparative terminée!")


if __name__ == "__main__":
    main()