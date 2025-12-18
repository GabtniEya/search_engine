"""
Script de test complet - Compare TF-IDF, BM25 et BOTH
Génère les évaluations et graphiques pour les 3 modèles
"""

import sys
import os
sys.path.append('src')

from indexer import Indexer
from search_engine import SearchEngine
from evaluator import Evaluator
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def create_index_for_model(model_name):
    """Crée un index pour un modèle spécifique"""
    print(f"\n{'='*70}")
    print(f"CRÉATION DE L'INDEX: {model_name.upper()}")
    print(f"{'='*70}")
    
    indexer = Indexer(model=model_name)
    indexer.build_index("data/metadata.json")
    
    # Sauvegarder dans un dossier spécifique
    output_dir = f"index_{model_name}"
    indexer.save_index(output_dir)
    
    return output_dir

def evaluate_model(model_name, index_path, ground_truth_path="tests/ground_truth.csv"):
    """Évalue un modèle"""
    print(f"\n{'='*70}")
    print(f"ÉVALUATION: {model_name.upper()}")
    print(f"{'='*70}")
    
    # Charger le moteur
    if model_name == 'both':
        # Tester différentes configurations
        configs = [
            {'alpha': 0.3, 'beta': 0.7, 'method': 'rrf'},
            {'alpha': 0.2, 'beta': 0.8, 'method': 'rrf'},
            {'alpha': 0.3, 'beta': 0.7, 'method': 'weighted'},
            {'alpha': 0.3, 'beta': 0.7, 'method': 'comb_mnz'}
        ]
        
        best_map = 0
        best_config = None
        best_results = None
        
        for config in configs:
            print(f"\n--- Test config: α={config['alpha']}, β={config['beta']}, method={config['method']} ---")
            
            engine = SearchEngine(
                os.path.join(index_path, "index.pkl"),
                alpha=config['alpha'],
                beta=config['beta']
            )
            
            evaluator = Evaluator(engine)
            
            # Modifier temporairement la méthode de recherche
            original_search = engine.search
            def search_wrapper(query_text, top_k=10, use_cache=True, method=config['method']):
                return original_search(query_text, top_k, use_cache, method)
            engine.search = search_wrapper
            
            results, summary = evaluator.evaluate_all(ground_truth_path, k=10)
            
            if summary['MAP'] > best_map:
                best_map = summary['MAP']
                best_config = config
                best_results = (results, summary)
        
        print(f"\n✅ Meilleure config: α={best_config['alpha']}, β={best_config['beta']}, method={best_config['method']}")
        print(f"   MAP: {best_map:.4f}")
        
        return best_results
    
    else:
        engine = SearchEngine(os.path.join(index_path, "index.pkl"))
        evaluator = Evaluator(engine)
        results, summary = evaluator.evaluate_all(ground_truth_path, k=10)
        
        return results, summary

def compare_models(results_dict):
    """Compare les résultats des 3 modèles"""
    print(f"\n{'='*70}")
    print("COMPARAISON DES MODÈLES")
    print(f"{'='*70}\n")
    
    # Tableau comparatif
    print(f"{'Modèle':<15} {'Précision':<12} {'Rappel':<12} {'F-mesure':<12} {'MAP':<12}")
    print("-" * 70)
    
    for model_name, (_, summary) in results_dict.items():
        print(f"{model_name.upper():<15} "
              f"{summary['avg_precision']:<12.4f} "
              f"{summary['avg_recall']:<12.4f} "
              f"{summary['avg_f_measure']:<12.4f} "
              f"{summary['MAP']:<12.4f}")
    
    # Graphique de comparaison
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))
    
    models = list(results_dict.keys())
    metrics = ['avg_precision', 'avg_recall', 'avg_f_measure', 'MAP']
    metric_names = ['Précision', 'Rappel', 'F-mesure', 'MAP']
    colors = ['#4CAF50', '#FF9800', '#2196F3']
    
    axes = [ax1, ax2, ax3, ax4]
    
    for ax, metric, name in zip(axes, metrics, metric_names):
        values = [results_dict[m][1][metric] for m in models]
        bars = ax.bar(models, values, color=colors, alpha=0.7)
        ax.set_title(name, fontsize=14, fontweight='bold')
        ax.set_ylabel('Score')
        ax.set_ylim(0, max(values) * 1.2)
        ax.grid(True, axis='y', alpha=0.3)
        
        # Ajouter les valeurs sur les barres
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{value:.3f}',
                   ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('tests/models_comparison.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ Graphique sauvegardé: tests/models_comparison.png")
    
    plt.close()
    
    # Déterminer le meilleur modèle
    best_model = max(results_dict.items(), key=lambda x: x[1][1]['MAP'])
    print(f"\n🏆 MEILLEUR MODÈLE: {best_model[0].upper()}")
    print(f"   MAP: {best_model[1][1]['MAP']:.4f}")

def main():
    """Pipeline complet de test"""
    
    # Vérifier que les données existent
    if not os.path.exists("data/metadata.json"):
        print("❌ data/metadata.json non trouvé")
        print("👉 Exécutez d'abord: python src/data_collector.py")
        return
    
    if not os.path.exists("tests/ground_truth.csv"):
        print("❌ tests/ground_truth.csv non trouvé")
        print("👉 Créez ce fichier avec vos requêtes de test")
        return
    
    print("""
╔═══════════════════════════════════════════════════════════════╗
║     TEST COMPLET - TF-IDF vs BM25 vs BOTH (Hybride)          ║
╚═══════════════════════════════════════════════════════════════╝
    """)
    
    models = ['tfidf', 'bm25', 'both']
    results_dict = {}
    
    # Étape 1: Créer les index
    print("\n📦 ÉTAPE 1: CRÉATION DES INDEX")
    print("="*70)
    
    for model in models:
        index_path = create_index_for_model(model)
    
    # Étape 2: Évaluer chaque modèle
    print("\n📊 ÉTAPE 2: ÉVALUATION DES MODÈLES")
    print("="*70)
    
    for model in models:
        index_path = f"index_{model}"
        results, summary = evaluate_model(model, index_path)
        results_dict[model] = (results, summary)
        
        # Sauvegarder les résultats
        import json
        os.makedirs(f"tests/{model}", exist_ok=True)
        
        with open(f"tests/{model}/results.json", 'w', encoding='utf-8') as f:
            json.dump({
                'summary': summary,
                'queries': results
            }, f, ensure_ascii=False, indent=2)
    
    # Étape 3: Comparer
    print("\n📈 ÉTAPE 3: COMPARAISON")
    print("="*70)
    
    compare_models(results_dict)
    
    # Rapport final
    print(f"\n{'='*70}")
    print("✅ TEST COMPLET TERMINÉ")
    print(f"{'='*70}")
    print("\n📁 Fichiers générés:")
    print("   - tests/models_comparison.png")
    for model in models:
        print(f"   - tests/{model}/results.json")
    print()

if __name__ == "__main__":
    main()