"""
Collecteur Wikipedia V2 - Gère les articles manquants et les doublons
"""

import requests
from bs4 import BeautifulSoup
import json
import os
import time
from datetime import datetime
from urllib.parse import quote
import random

class DataCollector:
    def __init__(self, output_dir="data/documents", min_length=100):
        self.output_dir = output_dir
        self.metadata = []
        self.min_length = min_length
        self.success_count = 0
        self.error_count = 0
        os.makedirs(output_dir, exist_ok=True)
        
        # Headers pour éviter les blocages
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                         "AppleWebKit/537.36 (KHTML, like Gecko) "
                         "Chrome/142.0.0.0 Safari/537.36",
            "Accept-Language": "fr-FR,fr;q=0.9",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"
        }
        
        # Mappage des titres incorrects vers les bons titres
        self.title_mapping = {
            "Football_(sport)": "Football",
            "Théorie_de_la_relativité": "Relativité",
            "Renaissance_(période_historique)": "Renaissance",
        }
    
    def extract_content(self, soup):
        """Extrait le contenu texte principal d'une page Wikipedia"""
        content_div = soup.find('div', {'id': 'mw-content-text'})
        if not content_div:
            content_div = soup.find('div', class_='mw-parser-output')
        
        if not content_div:
            return ""
        
        # Supprimer les éléments inutiles
        for tag in content_div.find_all(['script', 'style', 'nav', 'table', 'noscript']):
            tag.decompose()
        
        paragraphs = content_div.find_all('p')
        content = ' '.join([p.get_text() for p in paragraphs])
        
        # Nettoyer le texte
        content = content.replace('\n', ' ').replace('\r', ' ')
        content = ' '.join(content.split())  # Supprimer espaces multiples
        
        return content.strip()
    
    def fetch_article(self, topic, lang='fr', max_retries=3):
        """Télécharge un article avec retry automatique"""
        base_url = f"https://{lang}.wikipedia.org/wiki/"
        
        for attempt in range(max_retries):
            try:
                # Vérifier s'il existe un mappage
                search_topic = self.title_mapping.get(topic, topic)
                url = base_url + quote(search_topic)
                
                # Ajouter délai aléatoire pour éviter bloquer
                time.sleep(random.uniform(0.5, 2))
                
                response = requests.get(
                    url,
                    headers=self.headers,
                    timeout=10,
                    allow_redirects=True
                )
                
                if response.status_code == 200:
                    soup = BeautifulSoup(response.content, 'html.parser')
                    
                    # Récupérer le titre réel
                    title_tag = soup.find('h1', class_='firstHeading')
                    title = title_tag.text.strip() if title_tag else search_topic
                    
                    # Récupérer le contenu
                    content = self.extract_content(soup)
                    
                    # Vérifier la longueur
                    if len(content) >= self.min_length:
                        return {
                            'title': title,
                            'content': content,
                            'url': response.url,
                            'length': len(content),
                            'success': True
                        }
                    else:
                        return {
                            'success': False,
                            'reason': f'Contenu trop court ({len(content)} chars)'
                        }
                
                elif response.status_code == 404:
                    # Essayer avec une variante si c'est la première tentative
                    if attempt == 0 and topic != search_topic:
                        continue
                    return {'success': False, 'reason': 'Article non trouvé (404)'}
                
                else:
                    if attempt < max_retries - 1:
                        wait_time = (attempt + 1) * 2
                        time.sleep(wait_time)
                        continue
                    return {'success': False, 'reason': f'Erreur HTTP {response.status_code}'}
            
            except requests.exceptions.Timeout:
                if attempt < max_retries - 1:
                    time.sleep(3)
                    continue
                return {'success': False, 'reason': 'Timeout'}
            
            except requests.exceptions.ConnectionError:
                if attempt < max_retries - 1:
                    time.sleep(3)
                    continue
                return {'success': False, 'reason': 'Erreur de connexion'}
            
            except Exception as e:
                return {'success': False, 'reason': str(e)}
        
        return {'success': False, 'reason': 'Échec après tous les retries'}
    
    def collect_articles(self, topics):
        """Collecte tous les articles"""
        print(f"\n{'='*70}")
        print(f"DÉBUT DE LA COLLECTE - {len(topics)} articles à télécharger")
        print(f"{'='*70}\n")
        
        failed_topics = []
        
        for idx, topic in enumerate(topics, 1):
            print(f"[{idx}/{len(topics)}] Collecte: {topic}...", end=" ", flush=True)
            
            result = self.fetch_article(topic)
            
            if result['success']:
                doc_id = f"doc_{self.success_count + 1}"
                filepath = os.path.join(self.output_dir, f"{doc_id}.txt")
                
                # Sauvegarder le document
                with open(filepath, 'w', encoding='utf-8') as f:
                    f.write(result['content'])
                
                self.metadata.append({
                    'doc_id': doc_id,
                    'title': result['title'],
                    'url': result['url'],
                    'source': 'Wikipedia',
                    'date': datetime.now().strftime('%Y-%m-%d'),
                    'filepath': filepath,
                    'length': result['length']
                })
                
                self.success_count += 1
                print(f"✓ {result['title'][:40]}")
            
            else:
                self.error_count += 1
                print(f"✗ {result['reason']}")
                failed_topics.append((topic, result['reason']))
        
        self.save_metadata()
        self.print_summary(failed_topics)
        
        return failed_topics
    
    def add_replacement_articles(self, replacement_topics):
        """Ajoute des articles de remplacement pour les échecs"""
        print(f"\n{'='*70}")
        print(f"REMPLACEMENT DES ARTICLES MANQUANTS")
        print(f"{'='*70}\n")
        
        added = 0
        
        for idx, topic in enumerate(replacement_topics, 1):
            print(f"[Remplacement {idx}] Collecte: {topic}...", end=" ", flush=True)
            
            result = self.fetch_article(topic)
            
            if result['success']:
                doc_id = f"doc_{self.success_count + 1}"
                filepath = os.path.join(self.output_dir, f"{doc_id}.txt")
                
                with open(filepath, 'w', encoding='utf-8') as f:
                    f.write(result['content'])
                
                self.metadata.append({
                    'doc_id': doc_id,
                    'title': result['title'],
                    'url': result['url'],
                    'source': 'Wikipedia',
                    'date': datetime.now().strftime('%Y-%m-%d'),
                    'filepath': filepath,
                    'length': result['length']
                })
                
                self.success_count += 1
                added += 1
                print(f"✓ {result['title'][:40]}")
            else:
                print(f"✗ {result['reason']}")
        
        self.save_metadata()
        print(f"\n✓ {added} articles de remplacement ajoutés")
    
    def save_metadata(self):
        """Sauvegarde les métadonnées"""
        os.makedirs("data", exist_ok=True)
        metadata_path = os.path.join("data", "metadata.json")
        
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)
    
    def print_summary(self, failed_topics):
        """Affiche un résumé"""
        print(f"\n{'='*70}")
        print(f"RÉSUMÉ DE LA COLLECTE")
        print(f"{'='*70}")
        print(f"✓ Documents collectés: {self.success_count}")
        print(f"✗ Erreurs: {self.error_count}")
        print(f"📁 Dossier: {os.path.abspath(self.output_dir)}")
        
        if failed_topics:
            print(f"\n⚠️  Articles échoués:")
            for topic, reason in failed_topics:
                print(f"   - {topic}: {reason}")
        
        print(f"{'='*70}\n")


def main():
    # 60 sujets variés - Version complète
    topics = [
        # Informatique & IA (7)
        "Intelligence_artificielle", "Apprentissage_automatique",
        "Réseau_de_neurones_artificiels", "Traitement_du_langage_naturel",
        "Python_(langage)", "Algorithme", "Base_de_données",
        
        # Sciences (6)
        "Physique_quantique", "Relativité", "ADN",
        "Évolution_(biologie)", "Chimie_organique", "Astronomie",
        
        # Histoire (4)
        "Révolution_française", "Seconde_Guerre_mondiale",
        "Renaissance", "Empire_romain",
        
        # Géographie (5)
        "France", "République_française", "Tunisie", "Paris", "Sahara",
        
        # Culture (6)
        "Cinéma", "Musique", "Littérature", "Philosophie",
        "Art_contemporain", "Architecture",
        
        # Technologie (7)
        "Internet", "Blockchain", "Cloud_computing",
        "Cybersécurité", "5G", "Réalité_virtuelle", "Exploration_spatiale",
        
        # Économie (3)
        "Économie", "Capitalisme", "Développement_durable",
        
        # Sport (3)
        "Football", "Jeux_olympiques", "Tennis",
        
        # Santé (3)
        "Médecine", "Vaccination", "Nutrition",
        
        # Environnement (4)
        "Changement_climatique", "Biodiversité",
        "Énergie_renouvelable", "Pollution",
        
        # Divers (7 + compléments pour atteindre 60)
        "COVID-19", "Éducation", "Démocratie", "Droits_de_l'homme",
        "Robotique", "Informatique", "Mathématiques",
    ]
    
    # Compléments pour atteindre 60
    complements = [
        "Biotechnologie", "Ingénierie_génétique", "Neurobiologie",
        "Microbiologie", "Immunologie", "Pharmacologie",
        "Ergonomie", "Génie_civil", "Mécanique", "Électronique",
        "Mécanique_quantique", "Optique",
        "Écologie", "Foresterie", "Océanographie", "Météorologie",
    ]
    
    topics.extend(complements[:len(complements)])
    topics = topics[:60]
    
    print(f"\n📊 TOTAL: {len(topics)} sujets sélectionnés\n")
    
    collector = DataCollector(min_length=100)
    
    # Première collecte
    failed_topics = collector.collect_articles(topics)
    
    # Si moins de 60 documents, ajouter des remplacements
    if collector.success_count < 60:
        replacement_articles = [
            "Énergie", "Chimie", "Biologie", "Géologie",
            "Sociologie", "Psychologie", "Anthropologie",
            "Linguistique", "Sémantique", "Syntaxe",
            "Programmation", "Sécurité_informatique", "Réseaux_informatiques"
        ]
        
        needed = 60 - collector.success_count
        print(f"\n⚠️  Il manque {needed} article(s) pour atteindre 60")
        
        collector.add_replacement_articles(replacement_articles[:needed])
    
    # Résumé final
    print(f"\n{'='*70}")
    print(f"✅ COLLECTE FINALE")
    print(f"{'='*70}")
    print(f"📊 Total: {collector.success_count} documents")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()