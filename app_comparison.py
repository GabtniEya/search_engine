"""
Interface Web Streamlit avec COMPARAISON TF-IDF vs BM25
"""

import sys
import os
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

# Configuration
st.set_page_config(
    page_title="Moteur de Recherche - Comparaison TF-IDF vs BM25",
    page_icon="⚖️",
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
    .model-badge-bm25 {
        background-color: #2196F3;
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
    }
    .model-badge-tfidf {
        background-color: #FF9800;
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
    }
    .winner-badge {
        background-color: #4CAF50;
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_search_engine():
    """Charge le moteur de recherche avec comparaison"""
    try:
        if not os.path.exists("index/index.pkl"):
            return None, "L'index n'a pas été créé"
        
        from search_engine import SearchEngine
        
        engine = SearchEngine("index/index.pkl")
        return engine, None
    except ValueError as e:
        return None, str(e)
    except Exception as e:
        return None, f"Erreur: {str(e)}"


def display_comparison_result_card(result_bm25, result_tfidf, idx):
    """Affiche une carte de résultat avec comparaison"""
    col1, col2 = st.columns(2)
    
    # BM25
    with col1:
        st.markdown(f'<div class="model-badge-bm25">🤖 BM25</div>', unsafe_allow_html=True)
        if result_bm25:
            doc_info = result_bm25.get('metadata', {})
            st.markdown(f"**{idx}. {doc_info.get('title', 'Sans titre')}**")
            st.metric("Score", f"{result_bm25.get('score', 0):.4f}")
            st.caption(f"📄 {result_bm25.get('snippet', '')[:150]}...")
        else:
            st.info("Aucun résultat")
    
    # TF-IDF
    with col2:
        st.markdown(f'<div class="model-badge-tfidf">📐 TF-IDF</div>', unsafe_allow_html=True)
        if result_tfidf:
            doc_info = result_tfidf.get('metadata', {})
            st.markdown(f"**{idx}. {doc_info.get('title', 'Sans titre')}**")
            st.metric("Score", f"{result_tfidf.get('score', 0):.4f}")
            st.caption(f"📄 {result_tfidf.get('snippet', '')[:150]}...")
        else:
            st.info("Aucun résultat")
    
    # Accord/Désaccord
    if result_bm25 and result_tfidf:
        if result_bm25['doc_id'] == result_tfidf['doc_id']:
            st.success(f"✅ ACCORD: Même document au rang {idx}")
        else:
            st.warning(f"⚠️ DÉSACCORD: Documents différents")
    
    st.divider()


def main():
    # HEADER
    st.markdown('<h1 class="main-header">⚖️ Comparaison TF-IDF vs BM25</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # SIDEBAR
    with st.sidebar:
        st.title("⚙️ Configuration")
        
        engine, error = load_search_engine()
        
        if error:
            st.error(f"❌ {error}")
            st.info("👉 Créez l'index avec model='both'")
            st.code("python src/indexer.py")
            st.stop()
        
        if engine is None:
            st.error("❌ Impossible de charger le moteur")
            st.stop()
        
        st.success(f"✅ Moteur chargé (mode: {engine.indexer.model.upper()})")
        
        try:
            st.metric("📚 Documents", engine.indexer.N)
            st.metric("🔤 Termes", len(engine.indexer.inverted_index))
            
            # Vérifier les deux modèles
            has_tfidf = len(engine.indexer.tf_idf) > 0
            has_bm25 = len(engine.indexer.bm25_scores) > 0
            
            if has_tfidf and has_bm25:
                st.success("✅ TF-IDF disponible")
                st.success("✅ BM25 disponible")
            else:
                st.error("❌ Les deux modèles ne sont pas disponibles")
                st.stop()
        
        except Exception as e:
            st.error(f"Erreur: {e}")
        
        st.markdown("---")
        
        top_k = st.slider("Nombre de résultats", 5, 20, 10)
    
    # ONGLETS
    tab1, tab2, tab3 = st.tabs(["🔍 Recherche Comparative", "📊 Évaluation Comparative", "ℹ️ À propos"])
    
    # TAB 1: RECHERCHE COMPARATIVE
    with tab1:
        st.subheader("Comparez les résultats des deux modèles")
        
        col1, col2 = st.columns([4, 1])
        with col1:
            query = st.text_input("", placeholder="Entrez votre requête...", key="search_box", label_visibility="collapsed")
        with col2:
            search_button = st.button("🔍 Rechercher", type="primary")
        
        if search_button and query:
            try:
                with st.spinner("⏳ Recherche en cours avec les deux modèles..."):
                    comparison = engine.search_comparison(query, top_k=top_k)
                
                results_bm25 = comparison['bm25']['results']
                results_tfidf = comparison['tfidf']['results']
                time_bm25 = comparison['bm25']['time']
                time_tfidf = comparison['tfidf']['time']
                
                # Résumé
                st.markdown("### 📊 Résumé")
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("🤖 BM25 Résultats", len(results_bm25))
                with col2:
                    st.metric("📐 TF-IDF Résultats", len(results_tfidf))
                with col3:
                    st.metric("🤖 Temps BM25", f"{time_bm25:.4f}s")
                with col4:
                    st.metric("📐 Temps TF-IDF", f"{time_tfidf:.4f}s")
                
                # Taux d'accord
                overlap = comparison.get('overlap', 0)
                common_docs = comparison.get('common_docs', 0)
                
                st.info(f"🎯 Taux d'accord: {overlap*100:.1f}% ({common_docs} documents communs)")
                
                # Graphiques de comparaison des scores
                st.markdown("### 📈 Comparaison des Scores")
                
                scores_bm25 = [r.get('score', 0) for r in results_bm25]
                scores_tfidf = [r.get('score', 0) for r in results_tfidf]
                ranks = list(range(1, max(len(scores_bm25), len(scores_tfidf)) + 1))
                
                fig = go.Figure()
                
                fig.add_trace(go.Bar(
                    name='BM25',
                    x=ranks[:len(scores_bm25)],
                    y=scores_bm25,
                    marker_color='#2196F3'
                ))
                
                fig.add_trace(go.Bar(
                    name='TF-IDF',
                    x=ranks[:len(scores_tfidf)],
                    y=scores_tfidf,
                    marker_color='#FF9800'
                ))
                
                fig.update_layout(
                    title="Distribution des Scores par Rang",
                    xaxis_title="Rang",
                    yaxis_title="Score",
                    barmode='group',
                    height=400
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Résultats détaillés côte à côte
                st.markdown("### 📄 Résultats Détaillés (Côte à Côte)")
                
                max_results = max(len(results_bm25), len(results_tfidf))
                
                for i in range(max_results):
                    result_bm25 = results_bm25[i] if i < len(results_bm25) else None
                    result_tfidf = results_tfidf[i] if i < len(results_tfidf) else None
                    display_comparison_result_card(result_bm25, result_tfidf, i+1)
                
            except Exception as e:
                st.error(f"❌ Erreur: {e}")
        
        else:
            st.info("💡 Entrez une requête pour comparer les deux modèles")
            
            st.markdown("### 📌 Exemples")
            examples = [
                "intelligence artificielle",
                "réchauffement climatique",
                "révolution française"
            ]
            
            for ex in examples:
                if st.button(f"🔎 {ex}", key=f"ex_{ex}"):
                    st.rerun()
    
    # TAB 2: ÉVALUATION COMPARATIVE
    with tab2:
        st.subheader("📊 Évaluation Comparative des Modèles")
        
        ground_truth_path = "tests/ground_truth.csv"
        
        if not os.path.exists(ground_truth_path):
            st.warning("⚠️ Fichier ground_truth.csv non trouvé")
            
            if st.button("📝 Créer un fichier exemple"):
                os.makedirs("tests", exist_ok=True)
                with open(ground_truth_path, 'w', encoding='utf-8') as f:
                    f.write("query_id,query_text,relevant_docs\n")
                    f.write("1,intelligence artificielle,doc_1;doc_2;doc_3\n")
                    f.write("2,apprentissage automatique,doc_1;doc_2\n")
                st.success("✅ Fichier créé!")
                st.rerun()
        
        else:
            if st.button("🚀 Lancer l'évaluation comparative", type="primary"):
                try:
                    with st.spinner("⏳ Évaluation en cours..."):
                        from evaluator_comparison import EvaluatorComparison
                        
                        evaluator = EvaluatorComparison(engine)
                        summary_bm25, summary_tfidf, comparison = evaluator.evaluate_all_comparison(
                            ground_truth_path, k=10
                        )
                    
                    st.success("✅ Évaluation terminée!")
                    
                    # Afficher les résultats
                    st.markdown("### 🏆 Résultats Globaux")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown('<div class="model-badge-bm25">🤖 BM25</div>', unsafe_allow_html=True)
                        st.metric("Précision", f"{summary_bm25['avg_precision']:.4f}")
                        st.metric("Rappel", f"{summary_bm25['avg_recall']:.4f}")
                        st.metric("F-mesure", f"{summary_bm25['avg_f_measure']:.4f}")
                        st.metric("MAP", f"{summary_bm25['MAP']:.4f}")
                    
                    with col2:
                        st.markdown('<div class="model-badge-tfidf">📐 TF-IDF</div>', unsafe_allow_html=True)
                        st.metric("Précision", f"{summary_tfidf['avg_precision']:.4f}")
                        st.metric("Rappel", f"{summary_tfidf['avg_recall']:.4f}")
                        st.metric("F-mesure", f"{summary_tfidf['avg_f_measure']:.4f}")
                        st.metric("MAP", f"{summary_tfidf['MAP']:.4f}")
                    
                    # Graphique de comparaison
                    st.markdown("### 📈 Comparaison Visuelle")
                    
                    metrics = ['Précision', 'Rappel', 'F-mesure', 'MAP']
                    bm25_vals = [
                        summary_bm25['avg_precision'],
                        summary_bm25['avg_recall'],
                        summary_bm25['avg_f_measure'],
                        summary_bm25['MAP']
                    ]
                    tfidf_vals = [
                        summary_tfidf['avg_precision'],
                        summary_tfidf['avg_recall'],
                        summary_tfidf['avg_f_measure'],
                        summary_tfidf['MAP']
                    ]
                    
                    fig = go.Figure()
                    fig.add_trace(go.Bar(name='BM25', x=metrics, y=bm25_vals, marker_color='#2196F3'))
                    fig.add_trace(go.Bar(name='TF-IDF', x=metrics, y=tfidf_vals, marker_color='#FF9800'))
                    
                    fig.update_layout(
                        title="Comparaison des Métriques",
                        yaxis_title="Score",
                        barmode='group',
                        height=400
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Statistiques de victoires
                    st.markdown("### 🎯 Statistiques de Victoires")
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("🤖 BM25 meilleur", comparison['bm25_wins'])
                    with col2:
                        st.metric("📐 TF-IDF meilleur", comparison['tfidf_wins'])
                    with col3:
                        st.metric("⚖️ Égalité", comparison['ties'])
                    
                    # Déterminer le gagnant
                    if comparison['f_measure_diff'] > 0.01:
                        st.success(f"🏆 GAGNANT: BM25 (+{comparison['f_measure_diff']:.4f} F-mesure)")
                    elif comparison['f_measure_diff'] < -0.01:
                        st.success(f"🏆 GAGNANT: TF-IDF (+{-comparison['f_measure_diff']:.4f} F-mesure)")
                    else:
                        st.info("⚖️ Performance équivalente")
                    
                    # Sauvegarder les résultats
                    evaluator.save_comparison_results("tests")
                    evaluator.generate_comparison_charts("tests")
                    
                    st.success("✅ Résultats sauvegardés dans tests/")
                
                except Exception as e:
                    st.error(f"❌ Erreur: {e}")
    
    # TAB 3: À PROPOS
    with tab3:
        st.markdown("""
        ### ⚖️ Comparaison TF-IDF vs BM25
        
        Cette interface permet de comparer deux modèles de recherche:
        
        #### 🤖 BM25 (Best Matching 25)
        - Modèle probabiliste moderne
        - Prend en compte la saturation des termes
        - Normalisation par la longueur du document
        - Généralement plus performant
        
        #### 📐 TF-IDF (Term Frequency-Inverse Document Frequency)
        - Modèle vectoriel classique
        - Basé sur la fréquence des termes
        - Similarité cosinus entre vecteurs
        - Référence historique
        
        #### 🎯 Métriques d'Évaluation
        - **Précision**: Proportion de documents pertinents parmi les résultats
        - **Rappel**: Proportion de documents pertinents retrouvés
        - **F-mesure**: Moyenne harmonique de la précision et du rappel
        - **MAP**: Mean Average Precision
        
        ---
        
        **Version:** 3.0 (Comparaison)  
        **Technologies:** Python, Streamlit, Plotly, NLTK
        """)


if __name__ == "__main__":
    main()