"""
Interface Web avec Streamlit - MODERNISÉE ET STABLE
Version corrigée avec gestion complète des erreurs
"""

import sys
import os
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import json
from pathlib import Path

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

# Configuration de la page - DOIT être la première commande Streamlit
st.set_page_config(
    page_title="Moteur de Recherche Avancé",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personnalisé
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        color: #1E88E5;
        margin-bottom: 2rem;
    }
    .result-card {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 10px;
        margin-bottom: 1rem;
        border-left: 5px solid #1E88E5;
    }
    .score-badge {
        background-color: #4CAF50;
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
        margin-bottom: 0.5rem;
    }
    .metric-box {
        background-color: #e3f2fd;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_search_engine():
    """Charge le moteur de recherche (mis en cache)"""
    try:
        # Vérifier que l'index existe
        if not os.path.exists("index/index.pkl"):
            return None, "L'index n'a pas été créé"
        
        # Importer le moteur de recherche
        from search_engine import SearchEngine
        
        engine = SearchEngine("index/index.pkl")
        return engine, None
    except ImportError as e:
        return None, f"Module non trouvé: {str(e)}"
    except Exception as e:
        return None, f"Erreur: {str(e)}"


def display_result_card(result, idx):
    """Affiche une carte de résultat formatée"""
    try:
        doc_info = result.get('metadata', {})
        
        col1, col2 = st.columns([4, 1])
        
        with col1:
            st.markdown(f"""
            **{idx}. {doc_info.get('title', 'Sans titre')}**
            
            🔗 [Voir l'article]({doc_info.get('url', '#')})
            """)
        
        with col2:
            score = result.get('score', 0)
            st.markdown(f'<div class="score-badge">Score: {score:.4f}</div>', unsafe_allow_html=True)
        
        # Extrait
        snippet = result.get('snippet', 'Pas de contenu disponible')
        st.caption(f"📄 {snippet[:200]}...")
        
        st.divider()
    
    except Exception as e:
        st.error(f"Erreur lors de l'affichage du résultat {idx}: {e}")


def main():
    # ============ HEADER ============
    st.markdown('<h1 class="main-header">🔍 Moteur de Recherche Avancé</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # ============ SIDEBAR ============
    with st.sidebar:
        st.title("⚙️ Configuration")
        
        # Charger le moteur
        engine, error = load_search_engine()
        
        if error:
            st.error(f"❌ {error}")
            st.info("👉 Créez d'abord l'index avec: `python src/indexer.py`")
            st.stop()
        
        if engine is None:
            st.error("❌ Impossible de charger le moteur de recherche")
            st.stop()
        
        # Afficher les stats
        st.success(f"✅ Moteur chargé")
        
        try:
            st.metric("📚 Documents indexés", engine.indexer.N)
            st.metric("🔤 Termes uniques", len(engine.indexer.inverted_index))
            st.metric("📏 Longueur moyenne", f"{engine.indexer.avg_doc_length:.1f} termes")
            st.info(f"🤖 Modèle: **{engine.indexer.model.upper()}**")
        except Exception as e:
            st.warning(f"Impossible de charger les stats: {e}")
        
        st.markdown("---")
        
        # Paramètres
        st.subheader("📊 Paramètres de recherche")
        top_k = st.slider("Nombre de résultats", 5, 50, 10)
        
        st.markdown("---")
        
        # Historique
        if hasattr(engine, 'search_history') and engine.search_history:
            st.subheader("📋 Historique")
            st.metric("Recherches effectuées", len(engine.search_history))
            
            if st.button("🗑️ Réinitialiser l'historique"):
                engine.search_history = []
                st.rerun()
    
    # ============ ONGLETS ============
    tab1, tab2, tab3, tab4 = st.tabs(["🔍 Recherche", "📊 Évaluation", "📈 Statistiques", "ℹ️ À propos"])
    
    # ============ TAB 1: RECHERCHE ============
    with tab1:
        st.subheader("Recherchez dans la collection de documents")
        
        # Barre de recherche
        col1, col2 = st.columns([4, 1])
        with col1:
            query = st.text_input("", placeholder="Entrez votre requête...", key="search_box", label_visibility="collapsed")
        with col2:
            search_button = st.button("🔍 Rechercher", type="primary")
        
        if search_button and query:
            try:
                with st.spinner("⏳ Recherche en cours..."):
                    results, search_time = engine.search(query, top_k=top_k)[:2]
                
                # Résultats trouvés
                st.success(f"✅ {len(results)} résultats en {search_time:.4f}s")
                
                if results:
                    # Graphique des scores
                    scores = [r.get('score', 0) for r in results]
                    docs = [f"Doc {i+1}" for i in range(len(results))]
                    
                    fig = go.Figure(data=[
                        go.Bar(
                            x=docs,
                            y=scores,
                            marker=dict(
                                color=scores,
                                colorscale='Viridis',
                                showscale=True
                            ),
                            text=[f"{s:.3f}" for s in scores],
                            textposition='outside'
                        )
                    ])
                    fig.update_layout(
                        title="Distribution des scores de pertinence",
                        xaxis_title="Documents",
                        yaxis_title="Score",
                        height=350,
                        showlegend=False
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Afficher les résultats
                    st.markdown("### 📄 Résultats détaillés")
                    for idx, result in enumerate(results, 1):
                        display_result_card(result, idx)
                else:
                    st.warning("❌ Aucun résultat trouvé pour cette requête")
            
            except Exception as e:
                st.error(f"❌ Erreur lors de la recherche: {e}")
                st.info(f"Détails: {str(e)}")
        
        else:
            st.info("💡 Entrez une requête et cliquez sur 'Rechercher'")
            
            st.markdown("### 📌 Exemples de requêtes")
            example_queries = [
                "intelligence artificielle",
                "réchauffement climatique",
                "révolution française",
                "apprentissage automatique",
                "médecine et santé"
            ]
            
            for query_example in example_queries:
                if st.button(f"🔎 {query_example}", key=f"example_{query_example}"):
                    st.rerun()
    
    # ============ TAB 2: ÉVALUATION ============
    with tab2:
        st.subheader("📊 Évaluation du système")
        
        ground_truth_path = "tests/ground_truth.csv"
        
        if not os.path.exists(ground_truth_path):
            st.warning("⚠️ Fichier ground_truth.csv non trouvé")
            
            if st.button("📝 Créer un fichier exemple"):
                os.makedirs("tests", exist_ok=True)
                with open(ground_truth_path, 'w', encoding='utf-8') as f:
                    f.write("query_id,query_text,relevant_docs\n")
                    f.write("1,intelligence artificielle,doc_1;doc_2;doc_3\n")
                    f.write("2,apprentissage automatique,doc_1;doc_2\n")
                    f.write("3,réchauffement climatique,doc_40;doc_41\n")
                st.success("✅ Fichier créé! Modifiez-le avec vos jugements.")
                st.rerun()
        else:
            if st.button("🚀 Lancer l'évaluation", type="primary"):
                try:
                    with st.spinner("⏳ Évaluation en cours..."):
                        # Importer l'évaluateur
                        from evaluator import Evaluator
                        
                        evaluator = Evaluator(engine)
                        results, summary = evaluator.evaluate_all(ground_truth_path, k=10)
                    
                    # Afficher les résultats
                    st.success("✅ Évaluation complète!")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Précision", f"{summary.get('avg_precision', 0):.3f}")
                    with col2:
                        st.metric("Rappel", f"{summary.get('avg_recall', 0):.3f}")
                    with col3:
                        st.metric("F-mesure", f"{summary.get('avg_f_measure', 0):.3f}")
                    with col4:
                        st.metric("MAP", f"{summary.get('MAP', 0):.3f}")
                    
                    # Graphique
                    if results:
                        df = pd.DataFrame(results)
                        fig = go.Figure()
                        fig.add_trace(go.Bar(name='Précision', x=df['query_id'], y=df['precision']))
                        fig.add_trace(go.Bar(name='Rappel', x=df['query_id'], y=df['recall']))
                        fig.add_trace(go.Bar(name='F-mesure', x=df['query_id'], y=df['f_measure']))
                        fig.update_layout(
                            title="Métriques par requête",
                            xaxis_title="Requête",
                            yaxis_title="Score",
                            barmode='group',
                            height=400
                        )
                        st.plotly_chart(fig, use_container_width=True)
                        
                        st.dataframe(df, use_container_width=True)
                
                except Exception as e:
                    st.error(f"❌ Erreur lors de l'évaluation: {e}")
    
    # ============ TAB 3: STATISTIQUES ============
    with tab3:
        st.subheader("📈 Statistiques avancées")
        
        try:
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown('<div class="metric-box">📚 Documents<br>' + str(engine.indexer.N) + '</div>', unsafe_allow_html=True)
            
            with col2:
                st.markdown('<div class="metric-box">🔤 Termes<br>' + str(len(engine.indexer.inverted_index)) + '</div>', unsafe_allow_html=True)
            
            with col3:
                st.markdown(f'<div class="metric-box">📏 Longueur moyenne<br>{engine.indexer.avg_doc_length:.1f}</div>', unsafe_allow_html=True)
            
            st.markdown("---")
            
            # Distribution des longueurs
            st.markdown("### 📊 Distribution des longueurs")
            lengths = list(engine.indexer.doc_lengths.values())
            
            fig = px.histogram(lengths, nbins=20, title="Distribution des longueurs de documents")
            fig.update_layout(
                xaxis_title="Longueur (termes)",
                yaxis_title="Nombre de documents",
                height=350
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Top termes
            st.markdown("### 🔥 Top 20 termes")
            term_freqs = {term: len(postings) for term, postings in engine.indexer.inverted_index.items()}
            top_terms = sorted(term_freqs.items(), key=lambda x: x[1], reverse=True)[:20]
            
            df_terms = pd.DataFrame(top_terms, columns=['Terme', 'Fréquence'])
            fig = px.bar(df_terms, x='Terme', y='Fréquence', title="Termes les plus fréquents")
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)
        
        except Exception as e:
            st.error(f"Erreur: {e}")
    
    # ============ TAB 4: À PROPOS ============
    with tab4:
        st.subheader("ℹ️ À propos du projet")
        
        st.markdown("""
        ### 🎯 Moteur de Recherche Avancé
        
        Ce projet implémente un moteur de recherche complet avec:
        
        #### ✨ Fonctionnalités
        - 🤖 **Modèle BM25** pour une meilleure pertinence
        - 🔍 **Recherche intelligente** avec snippets
        - 💾 **Cache de recherche** pour les performances
        - 📊 **Évaluation complète** (Précision, Rappel, F-mesure, MAP)
        - 🎨 **Interface web moderne** avec Streamlit
        - 📈 **Visualisations** avec Plotly
        
        #### 📚 Corpus
        - 60 articles Wikipedia sur des sujets variés
        - Domains: IA, Sciences, Histoire, Technologie, Environnement, etc.
        
        #### 🛠️ Technologies
        - Python 3.8+
        - NLTK (NLP)
        - Streamlit (Web)
        - Plotly (Visualisations)
        
        ---
        
        **Version:** 2.0  
        **Date:** 2024
        """)


if __name__ == "__main__":
    main()