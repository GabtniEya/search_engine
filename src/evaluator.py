"""
Module d'évaluation COMPLET - Génère les métriques et graphiques
"""

import json
import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Pour éviter les problèmes d'affichage
from collections import defaultdict
import pandas as pd

class Evaluator:
    def __init__(self, engine):
        """
        Args:
            engine: Instance de SearchEngine
        """
        self.engine = engine
        self.results = []
        self.summary = {}
    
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
    
    def evaluate_query(self, query_text, relevant_docs, k=10):
        """Évalue une seule requête"""
        # Effectuer la recherche
        results, search_time = self.engine.search(query_text, top_k=k)[:2]
        
        # Extraire les doc_id des résultats
        retrieved_docs = [r['metadata']['doc_id'] for r in results]
        
        # Calculer les métriques
        precision = self.precision_at_k(retrieved_docs, relevant_docs, k)
        recall = self.recall_at_k(retrieved_docs, relevant_docs, k)
        f_measure = self.f_measure(precision, recall)
        avg_precision = self.average_precision(retrieved_docs, relevant_docs, k)
        
        return {
            'precision': precision,
            'recall': recall,
            'f_measure': f_measure,
            'average_precision': avg_precision,
            'retrieved_count': len(retrieved_docs),
            'relevant_count': len(relevant_docs),
            'search_time': search_time
        }
    
    def evaluate_all(self, ground_truth_path, k=10):
        """Évalue toutes les requêtes"""
        print("\n" + "="*70)
        print("DÉBUT DE L'ÉVALUATION")
        print("="*70 + "\n")
        
        ground_truth = self.load_ground_truth(ground_truth_path)
        
        if not ground_truth:
            print("✗ Aucune requête à évaluer")
            return [], {}
        
        all_precisions = []
        all_recalls = []
        all_f_measures = []
        all_ap = []
        
        for query_id, data in ground_truth.items():
            query_text = data['query_text']
            relevant_docs = data['relevant_docs']
            
            print(f"📊 Évaluation requête {query_id}: '{query_text}'...", end=" ")
            
            try:
                metrics = self.evaluate_query(query_text, relevant_docs, k)
                
                result = {
                    'query_id': query_id,
                    'query': query_text,
                    'precision': metrics['precision'],
                    'recall': metrics['recall'],
                    'f_measure': metrics['f_measure'],
                    'average_precision': metrics['average_precision'],
                    'search_time': metrics['search_time']
                }
                
                self.results.append(result)
                
                all_precisions.append(metrics['precision'])
                all_recalls.append(metrics['recall'])
                all_f_measures.append(metrics['f_measure'])
                all_ap.append(metrics['average_precision'])
                
                print(f"✓ P={metrics['precision']:.3f}, R={metrics['recall']:.3f}, F={metrics['f_measure']:.3f}")
            
            except Exception as e:
                print(f"✗ Erreur: {e}")
        
        # Calculer le résumé
        self.summary = {
            'avg_precision': np.mean(all_precisions) if all_precisions else 0,
            'avg_recall': np.mean(all_recalls) if all_recalls else 0,
            'avg_f_measure': np.mean(all_f_measures) if all_f_measures else 0,
            'MAP': np.mean(all_ap) if all_ap else 0,
            'num_queries': len(ground_truth)
        }
        
        self.print_summary()
        
        return self.results, self.summary
    
    def print_summary(self):
        """Affiche un résumé des résultats"""
        print("\n" + "="*70)
        print("RÉSUMÉ DES RÉSULTATS")
        print("="*70)
        print(f"Précision moyenne:    {self.summary['avg_precision']:.4f}")
        print(f"Rappel moyen:          {self.summary['avg_recall']:.4f}")
        print(f"F-mesure moyenne:      {self.summary['avg_f_measure']:.4f}")
        print(f"MAP (Mean Avg Prec):   {self.summary['MAP']:.4f}")
        print(f"Nombre de requêtes:    {self.summary['num_queries']}")
        print("="*70 + "\n")
    
    def save_results(self, output_dir="tests"):
        """Sauvegarde les résultats en JSON"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Sauvegarder les résultats détaillés
        results_path = os.path.join(output_dir, 'evaluation_results.json')
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump({
                'summary': self.summary,
                'queries': self.results
            }, f, ensure_ascii=False, indent=2)
        
        print(f"✓ Résultats sauvegardés: {results_path}")
    
    def generate_pr_curve(self, output_dir="tests"):
        """Génère la courbe Précision-Rappel"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Préparer les données
        queries = [r['query'] for r in self.results]
        precisions = [r['precision'] for r in self.results]
        recalls = [r['recall'] for r in self.results]
        
        # Créer le graphique
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4))
        
        # Graphique 1: Courbe Précision-Rappel
        ax1.plot(recalls, precisions, marker='o', linestyle='-', linewidth=2, markersize=8, color='#1E88E5')
        ax1.set_xlabel('Rappel', fontsize=12)
        ax1.set_ylabel('Précision', fontsize=12)
        ax1.set_title('Courbe Précision-Rappel', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(-0.05, 1.05)
        ax1.set_ylim(-0.05, 1.05)
        
        # Ajouter les points de données
        for i, query in enumerate(queries):
            ax1.annotate(f"Q{self.results[i]['query_id']}", 
                        xy=(recalls[i], precisions[i]), 
                        xytext=(5, 5), 
                        textcoords='offset points',
                        fontsize=9)
        
        # Graphique 2: Comparaison des métriques
        x = range(len(self.results))
        width = 0.25
        
        ax2.bar([i - width for i in x], precisions, width, label='Précision', color='#4CAF50')
        ax2.bar(x, recalls, width, label='Rappel', color='#FF9800')
        ax2.bar([i + width for i in x], [r['f_measure'] for r in self.results], width, label='F-mesure', color='#2196F3')
        
        ax2.set_xlabel('Requête', fontsize=12)
        ax2.set_ylabel('Score', fontsize=12)
        ax2.set_title('Métriques par Requête', fontsize=14, fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels([f"Q{r['query_id']}" for r in self.results])
        ax2.legend()
        ax2.grid(True, axis='y', alpha=0.3)
        
        # Graphique 3: Average Precision
        ap_scores = [r['average_precision'] for r in self.results]
        ax3.barh(range(len(self.results)), ap_scores, color='#9C27B0')
        ax3.set_yticks(range(len(self.results)))
        ax3.set_yticklabels([f"Q{r['query_id']}" for r in self.results])
        ax3.set_xlabel('Average Precision', fontsize=12)
        ax3.set_title('AP par Requête', fontsize=14, fontweight='bold')
        ax3.grid(True, axis='x', alpha=0.3)
        
        plt.tight_layout()
        
        # Sauvegarder
        pr_path = os.path.join(output_dir, 'pr_curve.png')
        plt.savefig(pr_path, dpi=300, bbox_inches='tight')
        print(f"✓ Courbe P-R sauvegardée: {pr_path}")
        
        plt.close()
    
    def generate_metrics_comparison(self, output_dir="tests"):
        """Génère un graphique de comparaison des métriques"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Créer un DataFrame
        df = pd.DataFrame(self.results)
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))
        
        # Graphique 1: Précision
        ax1.bar(range(len(df)), df['precision'], color='#4CAF50', alpha=0.7)
        ax1.axhline(y=self.summary['avg_precision'], color='red', linestyle='--', label=f"Moyenne: {self.summary['avg_precision']:.3f}")
        ax1.set_title('Précision par Requête', fontweight='bold')
        ax1.set_ylabel('Précision')
        ax1.set_xlabel('Requête')
        ax1.set_xticks(range(len(df)))
        ax1.set_xticklabels([f"Q{r}" for r in df['query_id']])
        ax1.set_ylim(0, 1)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Graphique 2: Rappel
        ax2.bar(range(len(df)), df['recall'], color='#FF9800', alpha=0.7)
        ax2.axhline(y=self.summary['avg_recall'], color='red', linestyle='--', label=f"Moyenne: {self.summary['avg_recall']:.3f}")
        ax2.set_title('Rappel par Requête', fontweight='bold')
        ax2.set_ylabel('Rappel')
        ax2.set_xlabel('Requête')
        ax2.set_xticks(range(len(df)))
        ax2.set_xticklabels([f"Q{r}" for r in df['query_id']])
        ax2.set_ylim(0, 1)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Graphique 3: F-mesure
        ax3.bar(range(len(df)), df['f_measure'], color='#2196F3', alpha=0.7)
        ax3.axhline(y=self.summary['avg_f_measure'], color='red', linestyle='--', label=f"Moyenne: {self.summary['avg_f_measure']:.3f}")
        ax3.set_title('F-mesure par Requête', fontweight='bold')
        ax3.set_ylabel('F-mesure')
        ax3.set_xlabel('Requête')
        ax3.set_xticks(range(len(df)))
        ax3.set_xticklabels([f"Q{r}" for r in df['query_id']])
        ax3.set_ylim(0, 1)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Graphique 4: Summary
        metrics = ['Précision', 'Rappel', 'F-mesure', 'MAP']
        values = [
            self.summary['avg_precision'],
            self.summary['avg_recall'],
            self.summary['avg_f_measure'],
            self.summary['MAP']
        ]
        colors = ['#4CAF50', '#FF9800', '#2196F3', '#9C27B0']
        
        bars = ax4.bar(metrics, values, color=colors, alpha=0.7)
        ax4.set_title('Résumé des Métriques', fontweight='bold', fontsize=14)
        ax4.set_ylabel('Score')
        ax4.set_ylim(0, 1)
        ax4.grid(True, axis='y', alpha=0.3)
        
        # Ajouter les valeurs sur les barres
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{value:.3f}',
                    ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        
        # Sauvegarder
        metrics_path = os.path.join(output_dir, 'metrics_comparison.png')
        plt.savefig(metrics_path, dpi=300, bbox_inches='tight')
        print(f"✓ Comparaison des métriques sauvegardée: {metrics_path}")
        
        plt.close()
    
    def generate_report(self, output_dir="tests"):
        """Génère un rapport texte"""
        os.makedirs(output_dir, exist_ok=True)
        
        report_path = os.path.join(output_dir, 'evaluation_report.txt')
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("RAPPORT D'ÉVALUATION DU MOTEUR DE RECHERCHE\n")
            f.write("="*70 + "\n\n")
            
            # Résumé général
            f.write("RÉSUMÉ GÉNÉRAL\n")
            f.write("-"*70 + "\n")
            f.write(f"Nombre de requêtes évaluées: {self.summary['num_queries']}\n")
            f.write(f"Précision moyenne: {self.summary['avg_precision']:.4f}\n")
            f.write(f"Rappel moyen: {self.summary['avg_recall']:.4f}\n")
            f.write(f"F-mesure moyenne: {self.summary['avg_f_measure']:.4f}\n")
            f.write(f"MAP (Mean Average Precision): {self.summary['MAP']:.4f}\n\n")
            
            # Résultats détaillés par requête
            f.write("RÉSULTATS PAR REQUÊTE\n")
            f.write("-"*70 + "\n")
            
            for result in self.results:
                f.write(f"\nRequête {result['query_id']}: \"{result['query']}\"\n")
                f.write(f"  Précision:          {result['precision']:.4f}\n")
                f.write(f"  Rappel:             {result['recall']:.4f}\n")
                f.write(f"  F-mesure:           {result['f_measure']:.4f}\n")
                f.write(f"  Average Precision:  {result['average_precision']:.4f}\n")
                f.write(f"  Temps de recherche: {result['search_time']:.4f}s\n")
            
            f.write("\n" + "="*70 + "\n")
            f.write("FIN DU RAPPORT\n")
            f.write("="*70 + "\n")
        
        print(f"✓ Rapport sauvegardé: {report_path}")


def main():
    """Exemple d'utilisation"""
    import sys
    sys.path.append('src')
    
    try:
        from search_engine import SearchEngine
    except ImportError:
        print("✗ search_engine.py non trouvé")
        return
    
    # Charger le moteur
    if not os.path.exists("index/index.pkl"):
        print("✗ Index non trouvé. Créez-le d'abord avec: python src/indexer.py")
        return
    
    engine = SearchEngine("index/index.pkl")
    
    # Créer l'évaluateur
    evaluator = Evaluator(engine)
    
    # Évaluer
    ground_truth_path = "tests/ground_truth.csv"
    
    if not os.path.exists(ground_truth_path):
        print(f"✗ {ground_truth_path} non trouvé")
        print("✓ Créez d'abord ce fichier avec des requêtes de test")
        return
    
    results, summary = evaluator.evaluate_all(ground_truth_path, k=10)
    
    # Générer les fichiers
    print("\n" + "="*70)
    print("GÉNÉRATION DES FICHIERS")
    print("="*70 + "\n")
    
    evaluator.save_results("tests")
    evaluator.generate_pr_curve("tests")
    evaluator.generate_metrics_comparison("tests")
    evaluator.generate_report("tests")
    
    print("\n" + "="*70)
    print("✅ TOUS LES FICHIERS GÉNÉRÉS")
    print("="*70)
    print("\n✓ Fichiers créés:")
    print("  - tests/evaluation_results.json")
    print("  - tests/pr_curve.png")
    print("  - tests/metrics_comparison.png")
    print("  - tests/evaluation_report.txt\n")


if __name__ == "__main__":
    main()