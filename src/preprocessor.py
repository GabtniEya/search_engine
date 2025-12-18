"""
Module de prétraitement de texte AMÉLIORÉ
Tokenization, normalisation, stop words NLTK, stemming avancé
"""

import re
import json
from collections import defaultdict

class TextPreprocessor:
    def __init__(self, language='french', use_nltk=True):
        self.language = language
        self.use_nltk = use_nltk
        self.stop_words = self.load_stop_words()
        
        # Initialiser NLTK si disponible
        if use_nltk:
            try:
                import nltk
                from nltk.stem.snowball import FrenchStemmer
                
                # Télécharger les ressources nécessaires
                try:
                    nltk.data.find('corpora/stopwords')
                except LookupError:
                    nltk.download('stopwords', quiet=True)
                
                self.stemmer = FrenchStemmer()
                self.nltk_available = True
                
                # Charger les stop words NLTK
                from nltk.corpus import stopwords
                self.stop_words.update(set(stopwords.words('french')))
                
                print("✓ NLTK activé avec stemmer français")
            except ImportError:
                self.nltk_available = False
                print("⚠ NLTK non disponible, utilisation du stemmer simple")
        else:
            self.nltk_available = False
    
    def load_stop_words(self):
        """Charge la liste étendue des stop words en français"""
        french_stop_words = {
            'le', 'la', 'les', 'un', 'une', 'des', 'de', 'du', 'à', 'au',
            'aux', 'et', 'ou', 'mais', 'donc', 'or', 'ni', 'car', 'ce',
            'cet', 'cette', 'ces', 'mon', 'ton', 'son', 'ma', 'ta', 'sa',
            'mes', 'tes', 'ses', 'notre', 'votre', 'leur', 'nos', 'vos',
            'leurs', 'je', 'tu', 'il', 'elle', 'nous', 'vous', 'ils', 'elles',
            'me', 'te', 'se', 'qui', 'que', 'quoi', 'dont', 'où', 'y', 'en',
            'sur', 'sous', 'dans', 'par', 'pour', 'avec', 'sans', 'vers',
            'chez', 'être', 'avoir', 'faire', 'dit', 'plus', 'moins', 'très',
            'tout', 'toute', 'tous', 'toutes', 'si', 'ne', 'pas', 'non',
            'oui', 'peut', 'être', 'était', 'été', 'sont', 'ont', 'fait',
            'comme', 'encore', 'aussi', 'après', 'avant', 'entre', 'pendant',
            'depuis', 'jusque', 'selon', 'contre', 'quel', 'quelle', 'quels',
            'quelles', 'lequel', 'laquelle', 'lesquels', 'lesquelles',
            'celui', 'celle', 'ceux', 'celles', 'ceci', 'cela', 'ça',
            'même', 'autres', 'autre', 'certain', 'certains', 'certaine',
            'certaines', 'tel', 'telle', 'tels', 'telles', 'aucun', 'aucune',
            'nul', 'nulle', 'chaque', 'quelque', 'quelques', 'plusieurs'
        }
        return french_stop_words
    
    def tokenize(self, text):
        """
        Tokenize le texte en mots avec meilleure gestion des caractères spéciaux
        """
        # Convertir en minuscules
        text = text.lower()
        
        # Remplacer les apostrophes et traits d'union par des espaces
        text = re.sub(r"['\-]", ' ', text)
        
        # Supprimer la ponctuation et garder seulement les lettres
        text = re.sub(r'[^a-zàâäéèêëïîôùûüÿæœç\s]', ' ', text)
        
        # Supprimer les espaces multiples
        text = re.sub(r'\s+', ' ', text)
        
        # Découper en mots
        tokens = text.split()
        
        return tokens
    
    def remove_stop_words(self, tokens):
        """
        Supprime les stop words avec gestion des mots trop courts
        """
        return [token for token in tokens 
                if token not in self.stop_words and len(token) > 2]
    
    def simple_stem(self, word):
        """
        Stemming simple en français (backup si NLTK indisponible)
        """
        suffixes = [
            'issement', 'issements', 'ement', 'ements',
            'ation', 'ations', 'ateur', 'ateurs', 
            'atrice', 'atrices', 'isme', 'ismes', 'iste', 'istes',
            'able', 'ables', 'ible', 'ibles', 'eux', 'euse', 'euses',
            'ment', 'ments', 'ité', 'ités', 'ance', 'ances', 'ence', 'ences',
            'age', 'ages', 'ant', 'ants', 'ent', 'ents',
            'ais', 'ait', 'aient', 'ions', 'iez',
            'er', 'ez', 'ons', 'é', 'ée', 'és', 'ées', 
            'aux', 's', 'x'
        ]
        
        suffixes.sort(key=len, reverse=True)
        
        for suffix in suffixes:
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                return word[:-len(suffix)]
        
        return word
    
    def stem_word(self, word):
        """
        Applique le stemming (NLTK ou simple)
        """
        if self.nltk_available:
            try:
                return self.stemmer.stem(word)
            except:
                return self.simple_stem(word)
        else:
            return self.simple_stem(word)
    
    def preprocess(self, text, use_stemming=True):
        """
        Pipeline complet de prétraitement AMÉLIORÉ
        """
        # Tokenization
        tokens = self.tokenize(text)
        
        # Suppression des stop words et tokens courts
        tokens = self.remove_stop_words(tokens)
        
        # Stemming optionnel
        if use_stemming:
            tokens = [self.stem_word(t) for t in tokens]
        
        # Dédoublonnage tout en gardant l'ordre (pour certaines analyses)
        # Note: On ne dédoublonne pas ici pour garder les fréquences
        
        return tokens
    
    def preprocess_query(self, query, use_stemming=True):
        """
        Prétraite une requête utilisateur
        """
        return self.preprocess(query, use_stemming)
    
    def get_vocabulary_size(self, tokens):
        """
        Retourne le nombre de termes uniques
        """
        return len(set(tokens))
    
    def extract_keywords(self, text, top_n=10):
        """
        Extrait les mots-clés principaux d'un texte
        """
        from collections import Counter
        
        tokens = self.preprocess(text, use_stemming=True)
        freq = Counter(tokens)
        
        return freq.most_common(top_n)


def test_preprocessor():
    """Teste le préprocessor amélioré"""
    preprocessor = TextPreprocessor(use_nltk=True)
    
    test_text = """
    L'intelligence artificielle est un domaine de l'informatique qui vise à créer 
    des machines capables de simuler l'intelligence humaine. Les algorithmes 
    d'apprentissage automatique permettent aux ordinateurs d'apprendre à partir 
    des données sans être explicitement programmés. Ces technologies révolutionnent
    de nombreux secteurs comme la santé, les transports et l'éducation.
    """
    
    print("="*70)
    print("TEST DU PRÉPROCESSEUR AMÉLIORÉ")
    print("="*70)
    print("\nTexte original:")
    print(test_text)
    print("\n" + "-"*70 + "\n")
    
    # Tokenization
    tokens = preprocessor.tokenize(test_text)
    print(f"1. Tokens bruts ({len(tokens)}): ")
    print(tokens[:15])
    print("\n")
    
    # Sans stop words
    tokens_no_sw = preprocessor.remove_stop_words(tokens)
    print(f"2. Sans stop words ({len(tokens_no_sw)}): ")
    print(tokens_no_sw[:15])
    print("\n")
    
    # Avec stemming
    tokens_processed = preprocessor.preprocess(test_text, use_stemming=True)
    print(f"3. Après stemming ({len(tokens_processed)}): ")
    print(tokens_processed[:15])
    print("\n")
    
    # Vocabulaire unique
    vocab_size = preprocessor.get_vocabulary_size(tokens_processed)
    print(f"4. Taille du vocabulaire: {vocab_size} termes uniques")
    print("\n")
    
    # Mots-clés
    keywords = preprocessor.extract_keywords(test_text, top_n=5)
    print(f"5. Top 5 mots-clés:")
    for word, freq in keywords:
        print(f"   - {word}: {freq} occurrences")
    print("\n")
    
    # Test sur une requête
    query = "Comment fonctionnent les algorithmes d'apprentissage automatique ?"
    query_tokens = preprocessor.preprocess_query(query)
    print(f"6. Requête: {query}")
    print(f"   Tokens: {query_tokens}")


if __name__ == "__main__":
    test_preprocessor()