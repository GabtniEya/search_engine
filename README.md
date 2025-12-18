# Moteur de Recherche Web en Python

## 📖 Description

Ce projet implémente un moteur de recherche complet basé sur le **modèle vectoriel avec TF-IDF**. Il permet d'indexer des documents web et de rechercher des informations de manière efficace.

## 🎯 Modèle de RI Choisi

**Modèle Vectoriel avec TF-IDF et Similarité Cosinus**

### Justification du choix :
- **Simplicité d'implémentation** : Le modèle vectoriel est bien documenté et facile à comprendre
- **Performance** : Excellent compromis entre qualité des résultats et temps de calcul
- **Extensibilité** : Facile à améliorer avec des variantes (BM25, normalisation, etc.)
- **Ranking naturel** : La similarité cosinus produit des scores normalisés entre 0 et 1

### Formules utilisées :

**TF-IDF** :
```
TF-IDF(t,d) = TF(t,d) × IDF(t)
```
où :
- `TF(t,d) = freq(t,d) / |d|` (fréquence normalisée)
- `IDF(t) = log(N / df(t))` (inverse document frequency)

**Similarité Cosinus** :
```
sim(q,d) = (q · d) / (||q|| × ||d||)
```

## 🏗️ Architecture

```
search_engine/
│
├── data/
│   ├── documents/          # Documents collectés (50+)
│   └── metadata.json       # Métadonnées (titre, URL, date)
│
├── src/
│   ├── collector.py        # Module de collecte (Wikipedia)
│   ├── preprocessor.py     # Tokenization, normalisation, stemming
│   ├── indexer.py          # Index inversé et calcul TF-IDF
│   ├── search_engine.py    # Recherche et ranking
│   └── evaluator.py        # Évaluation (P, R, F, MAP)
│
├── index/
│   ├── index.pkl           # Index sauvegardé (pickle)
│   └── index.json          # Index lisible (JSON)
│
├── tests/
│   ├── ground_truth.csv    # Jugements de pertinence
│   ├── evaluation_results.json
│   └── evaluation_report.txt
│
├── main.py                 # Interface CLI
├── requirements.txt        # Dépendances
└── README.md              # Ce fichier
```

## 📦 Installation

### 1. Cloner le dépôt
```bash
git clone https://github.com/votre-username/search-engine.git
cd search-engine
```

### 2. Créer un environnement virtuel (recommandé)
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows
```

### 3. Installer les dépendances
```bash
pip install -r requirements.txt
```

## 🚀 Utilisation

### Mode Simple (Recommandé)

Lancez l'interface CLI interactive :
```bash
python main.py
```

Suivez le menu :
1. **Collecter des documents** : Télécharge 50+ articles Wikipedia
2. **Créer l'index** : Construit l'index inversé et calcule TF-IDF
3. **Rechercher** : Mode interactif de recherche
4. **Évaluer** : Évalue les performances du système
5. **Statistiques** : Affiche les stats de l'index

### Mode Avancé (Utilisation des modules séparément)

#### 1. Collecte de documents
```bash
python src/collector.py
```

#### 2. Indexation
```bash
python src/indexer.py
```

#### 3. Recherche
```bash
python src/search_engine.py
```

#### 4. Évaluation
```bash
python src/evaluator.py
```

## 💡 Exemples de Recherche

```
Entrez votre requête: intelligence artificielle

RÉSULTATS POUR: "intelligence artificielle"
================================================================
Trouvé 10 résultats en 0.0234 secondes

1. Intelligence artificielle
   Score: 0.8542
   Source: https://fr.wikipedia.org/wiki/Intelligence_artificielle
   Extrait: L'intelligence artificielle est un ensemble de théories...

2. Apprentissage automatique
   Score: 0.7123
   Source: https://fr.wikipedia.org/wiki/Apprentissage_automatique
   Extrait: L'apprentissage automatique est un champ d'étude...
```

## 📊 Évaluation

### Requêtes de Test

Le fichier `tests/ground_truth.csv` contient les requêtes de test :

| ID | Requête | Documents pertinents |
|----|---------|---------------------|
| 1 | intelligence artificielle | doc_1, doc_2, doc_3 |
| 2 | apprentissage automatique | doc_1, doc_2, doc_4 |
| 3 | réchauffement climatique | doc_40, doc_41, doc_42 |
| 4 | révolution française | doc_13, doc_14, doc_15 |
| 5 | physique quantique | doc_8, doc_9, doc_10 |

### Métriques Calculées

- **Précision** : Documents pertinents trouvés / Documents retournés
- **Rappel** : Documents pertinents trouvés / Documents pertinents totaux
- **F-mesure** : Moyenne harmonique de P et R
- **MAP** : Mean Average Precision

## 📈 Résultats Attendus

| Métrique | Valeur typique |
|----------|---------------|
| Précision moyenne | 0.65 - 0.85 |
| Rappel moyen | 0.60 - 0.80 |
| F-mesure | 0.62 - 0.82 |
| MAP | 0.55 - 0.75 |

## 🔧 Technologies Utilisées

- **Python 3.8+**
- **BeautifulSoup4** : Parsing HTML
- **Requests** : Requêtes HTTP
- **NumPy** : Calculs numériques
- **JSON/Pickle** : Sauvegarde de l'index

## 🎓 Concepts de RI Implémentés

✅ **Collecte de données** : Web scraping Wikipedia  
✅ **Prétraitement** : Tokenization, normalisation, stop words, stemming  
✅ **Index inversé** : Structure terme → [(doc, freq), ...]  
✅ **TF-IDF** : Pondération des termes  
✅ **Recherche vectorielle** : Similarité cosinus  
✅ **Ranking** : Tri par score décroissant  
✅ **Évaluation** : Précision, Rappel, F-mesure, MAP  

## 📝 Améliorations Possibles

- Implémentation de BM25
- Expansion de requêtes
- Interface web (Flask/Streamlit)
- Support des synonymes
- Indexation distribuée
- Recherche multi-lingue

## 👥 Auteur

**Votre Nom**  
Projet de Recherche d'Information - 2024

## 📄 Licence

MIT License