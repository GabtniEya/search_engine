"""
Interface en ligne de commande pour le moteur de recherche
"""

import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from search_engine import SearchEngine
from indexer import Indexer
from evaluator import Evaluator
from collector import DataCollector

def print_menu():
    """Affiche le menu principal"""
    print("\n" + "="*70)
    print("MOTEUR DE RECHERCHE WEB")
    print("="*70)
    print("\nOptions:")
    print("  1. Collecter des documents")
    print("  2. Créer/Reconstruire l'index")
    print("  3. Rechercher des documents")
    print("  4. Évaluer le système")
    print("  5. Afficher les statistiques")
    print("  6. Quitter")
    print("-"*70)

def collect_documents():
    """Lance la collecte de documents"""
    print("\n--- COLLECTE DE DOCUMENTS ---")
    
    # Demander le nombre de documents
    try:
        nb_docs = int(input("Nombre de documents à collecter (minimum 50): "))
        if nb_docs < 50:
            print("⚠ Le nombre minimum est 50. Passage à 50 documents.")
            nb_docs = 50
    except ValueError:
        print("⚠ Valeur invalide. Collecte de 50 documents par défaut.")
        nb_docs = 50
    
    # Liste de sujets
    topics = [
        "Intelligence_artificielle", "Apprentissage_automatique", 
        "Réseau_de_neurones_artificiels", "Traitement_du_langage_naturel",
        "Python_(langage)", "Algorithme", "Base_de_données",
        "Physique_quantique", "Théorie_de_la_relativité", "ADN",
        "Évolution_(biologie)", "Chimie_organique", "Astronomie",
        "Révolution_française", "Seconde_Guerre_mondiale", 
        "Renaissance_(période_historique)", "Empire_romain",
        "France", "Tunisie", "Paris", "Sahara",
        "Cinéma", "Musique", "Littérature", "Philosophie",
        "Art_contemporain", "Architecture",
        "Internet", "Blockchain", "Cloud_computing", 
        "Cybersécurité", "5G", "Réalité_virtuelle",
        "Économie", "Capitalisme", "Développement_durable",
        "Football", "Jeux_olympiques", "Tennis",
        "Médecine", "Vaccination", "Nutrition",
        "Réchauffement_climatique", "Biodiversité", 
        "Énergie_renouvelable", "Pollution",
        "COVID-19", "Éducation", "Démocratie", 
        "Droits_de_l'homme", "Technologie_spatiale",
        "Robotique", "Informatique", "Mathématiques",
        "Histoire", "Géographie", "Biologie"
    ]
    
    # Collecter
    collector = DataCollector()
    collector.collect_wikipedia_articles(topics[:nb_docs])
    
    input("\nAppuyez sur Entrée pour continuer...")

def build_index():
    """Construit l'index"""
    print("\n--- CONSTRUCTION DE L'INDEX ---")
    
    if not os.path.exists("data/metadata.json"):
        print("⚠ Aucun document trouvé. Veuillez d'abord collecter des documents.")
        input("\nAppuyez sur Entrée pour continuer...")
        return
    
    confirm = input("Cela va écraser l'index existant. Continuer? (o/n): ")
    if confirm.lower() != 'o':
        return
    
    indexer = Indexer()
    indexer.build_index("data/metadata.json")
    indexer.save_index("index")
    
    input("\nAppuyez sur Entrée pour continuer...")

def search_documents():
    """Lance la recherche interactive"""
    print("\n--- RECHERCHE DE DOCUMENTS ---")
    
    if not os.path.exists("index/index.pkl"):
        print("⚠ Aucun index trouvé. Veuillez d'abord créer l'index.")
        input("\nAppuyez sur Entrée pour continuer...")
        return
    
    try:
        engine = SearchEngine("index/index.pkl")
        engine.interactive_search()
    except Exception as e:
        print(f"✗ Erreur lors du chargement du moteur: {e}")
        input("\nAppuyez sur Entrée pour continuer...")

def evaluate_system():
    """Lance l'évaluation du système"""
    print("\n--- ÉVALUATION DU SYSTÈME ---")
    
    if not os.path.exists("index/index.pkl"):
        print("⚠ Aucun index trouvé. Veuillez d'abord créer l'index.")
        input("\nAppuyez sur Entrée pour continuer...")
        return
    
    if not os.path.exists("tests/ground_truth.csv"):
        print("⚠ Fichier ground_truth.csv non trouvé dans tests/")
        create = input("Voulez-vous créer un fichier d'exemple? (o/n): ")
        
        if create.lower() == 'o':
            create_example_ground_truth()
    
    try:
        engine = SearchEngine("index/index.pkl")
        evaluator = Evaluator(engine)
        
        results, summary = evaluator.evaluate_all("tests/ground_truth.csv", k=10)
        evaluator.save_results(results, summary)
        
        report = evaluator.generate_report(results, summary)
        print("\n" + report)
        
        with open("tests/evaluation_report.txt", 'w', encoding='utf-8') as f:
            f.write(report)
        
        print("\n✓ Rapport sauvegardé dans tests/evaluation_report.txt")
        
    except Exception as e:
        print(f"✗ Erreur lors de l'évaluation: {e}")
    
    input("\nAppuyez sur Entrée pour continuer...")

def create_example_ground_truth():
    """Crée un fichier d'exemple de jugements de pertinence"""
    os.makedirs("tests", exist_ok=True)
    
    with open("tests/ground_truth.csv", 'w', encoding='utf-8') as f:
        f.write("query_id,query_text,relevant_docs\n")
        f.write("1,intelligence artificielle,doc_1;doc_2;doc_3\n")
        f.write("2,apprentissage automatique,doc_1;doc_2;doc_4\n")
        f.write("3,réchauffement climatique,doc_40;doc_41;doc_42\n")
        f.write("4,révolution française,doc_13;doc_14;doc_15\n")
        f.write("5,physique quantique,doc_8;doc_9;doc_10\n")
    
    print("✓ Fichier d'exemple créé dans tests/ground_truth.csv")
    print("⚠ Vous devez modifier ce fichier avec vos propres jugements de pertinence!")

def display_statistics():
    """Affiche les statistiques du système"""
    print("\n--- STATISTIQUES DU SYSTÈME ---")
    
    if not os.path.exists("index/index.pkl"):
        print("⚠ Aucun index trouvé.")
        input("\nAppuyez sur Entrée pour continuer...")
        return
    
    try:
        indexer = Indexer()
        indexer.load_index("index/index.pkl")
        indexer.display_statistics()
    except Exception as e:
        print(f"✗ Erreur: {e}")
    
    input("\nAppuyez sur Entrée pour continuer...")

def main():
    """Fonction principale"""
    while True:
        print_menu()
        
        choice = input("Votre choix: ").strip()
        
        if choice == '1':
            collect_documents()
        elif choice == '2':
            build_index()
        elif choice == '3':
            search_documents()
        elif choice == '4':
            evaluate_system()
        elif choice == '5':
            display_statistics()
        elif choice == '6':
            print("\nAu revoir!")
            sys.exit(0)
        else:
            print("⚠ Choix invalide. Veuillez réessayer.")
            input("\nAppuyez sur Entrée pour continuer...")

if __name__ == "__main__":
    main()