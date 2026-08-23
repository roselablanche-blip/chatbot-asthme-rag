import os
import streamlit as st
import google.generativeai as genai
from tavily import TavilyClient
import chromadb
from sentence_transformers import SentenceTransformer

# ==========================================
# 1. CONFIGURATION DE LA PAGE STREAMLIT
# ==========================================
st.set_page_config(
    page_title="Assistant Santé Asthme",
    page_icon="🫁",
    layout="centered"
)

st.title("🫁 Assistant Intelligent & Sensibilisation sur l'Asthme")
st.caption("Projet de Master 1 - DIT | Assistant médical basé sur des sources vérifiées (OMS, GINA, Ameli)")

# ==========================================
# 2. GESTION SÉCURISÉE DES CLÉS API
# ==========================================
# Récupération depuis st.secrets (pour Streamlit Cloud) ou variables d'environnement (local)
GEMINI_API_KEY = st.secrets.get("GEMINI_API_KEY", os.getenv("GEMINI_API_KEY"))
TAVILY_API_KEY = st.secrets.get("TAVILY_API_KEY", os.getenv("TAVILY_API_KEY"))

if not GEMINI_API_KEY:
    st.error("⚠️ La clé API Gemini est manquante. Veuillez la configurer dans les Secrets Streamlit ou le fichier .env.")
    st.stop()

# Configuration du modèle Gemini (LLM)
genai.configure(api_key=GEMINI_API_KEY)
llm_model = genai.GenerativeModel("gemini-1.5-flash")

# Configuration du client Tavily (Search Fallback)
tavily_client = TavilyClient(api_key=TAVILY_API_KEY) if TAVILY_API_KEY else None


# ==========================================
# 3. BASE VECTORIELLE LOCALE (CHROMADB)
# ==========================================
@st.cache_resource
def load_vector_db():
    # Chargement du modèle d'embeddings multilingue
    embedder = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    
    # Initialisation du client ChromaDB en mémoire
    client = chromadb.Client()
    collection = client.get_or_create_collection(name="asthme_corpus")
    
    # Injection du corpus médical initial de démonstration (Niveau 1 & Niveau 2)
    if collection.count() == 0:
        docs = [
            "L'asthme est une maladie chronique non transmissible caractérisée par des crises récurrentes d'essoufflement et de sifflements respiratoires. Source : OMS",
            "Les facteurs déclenchants de l'asthme incluent la poussière, la fumée, les feux de biomasse, le pollen et les infections respiratoires. Source : OMS",
            "En cas de crise d'asthme aiguë (difficulté sévère à parler, lèvres bleues, rétraction du thorax), il s'agit d'une urgence médicale absolue. Source : GINA / Ameli",
            "En Afrique subsaharienne, l'harmattan et la poussière saisonnière sont des facteurs de risque environnementaux majeurs déclenchant des exacerbations. Source : OMS AFRO"
        ]
        metadatas = [
            {"source": "OMS", "niveau": "international"},
            {"source": "OMS", "niveau": "international"},
            {"source": "GINA / Ameli", "niveau": "urgence"},
            {"source": "OMS AFRO", "niveau": "contexte_afrique"}
        ]
        ids = [f"id_{i}" for i in range(len(docs))]
        embeddings = embedder.encode(docs).tolist()
        
        collection.add(
            documents=docs,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )
    return collection, embedder

collection, embedder = load_vector_db()


# ==========================================
# 4. MODULE DE DÉTECTION DES URGENCES
# ==========================================
def check_emergency(question: str) -> bool:
    keywords = ["urgence", "étouffe", "étouffer", "lèvres bleues", "ne peux plus respirer", "crise grave", "détresse"]
    return any(kw in question.lower() for kw in keywords)


# ==========================================
# 5. HISTORIQUE DE LA CONVERSATION STREAMLIT
# ==========================================
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": "Bonjour ! Je suis votre assistant virtuel sur l'asthme. Posez-moi vos questions sur les symptômes, la prévention ou les traitements."}
    ]

# Affichage des messages passés
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])


# ==========================================
# 6. PIPELINE TRAITEMENT DE LA QUESTION
# ==========================================
if user_input := st.chat_input("Ex : Quels sont les symptômes de l'asthme ?"):
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.chat_message("user").write(user_input)

    # --- 6.1 ALERTE URGENCE PRIORITAIRE ---
    if check_emergency(user_input):
        alert_msg = (
            "🚨 **ATTENTION - URGENCE MÉDICALE POSSIBLE**\n\n"
            "Si vous ou la personne présentez une difficulté respiratoire grave, une impossibilité de parler, "
            "ou des lèvres/ongles bleutés, **contactez immédiatement le service d'urgence médicale local ou rendez-vous à l'hôpital le plus proche.**"
        )
        st.session_state.messages.append({"role": "assistant", "content": alert_msg})
        st.chat_message("assistant").error(alert_msg)
        st.stop()

    # --- 6.2 RECHERCHE VECTORIELLE CHROMADB ---
    query_embedding = embedder.encode([user_input]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=2)
    
    context_text = ""
    sources_used = []

    if results and results["documents"] and len(results["documents"][0]) > 0:
        for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
            context_text += f"- {doc}\n"
            sources_used.append(meta.get("source", "Source inconnue"))

    # --- 6.3 FALLBACK TAVILY (Recherche Web Restreinte) ---
    if not context_text.strip() and tavily_client:
        try:
            web_res = tavily_client.search(
                query=f"asthme {user_input}",
                include_domains=["who.int", "ginasthma.org", "ameli.fr"],
                max_results=2
            )
            for res in web_res.get("results", []):
                context_text += f"- {res['content']}\n"
                sources_used.append(res['url'])
        except Exception as e:
            pass

    # --- 6.4 GESTION DE L'ABSENCE DE DONNÉES ---
    if not context_text.strip():
        context_text = "Aucune information médicale spécifique disponible dans la base de connaissances."

    # --- 6.5 PROMPT SYSTÈME CONTRAINT ---
    system_prompt = f"""
    Tu es un assistant virtuel spécialisé dans l'information et la sensibilisation sur l'asthme.
    Ta mission est de répondre à la question de l'utilisateur de manière claire, bienveillante et pédagogique.

    CONSEILS STRICTS :
    1. Réponds UNIQUEMENT en t'appuyant sur le contexte médical fourni ci-dessous.
    2. Si le contexte ne contient pas la réponse, dis poliment que tu ne disposes pas de l'information et invite l'utilisateur à consulter un professionnel de santé.
    3. Ne fabrique aucune information médicale en dehors de ce contexte.
    4. Cite systématiquement la source exacte à la fin de ta réponse.

    CONTEXTE MÉDICAL EXTRAIT :
    {context_text}

    QUESTION UTILISATEUR :
    {user_input}
    """

    # --- 6.6 GÉNÉRATION GEMINI ET AFFICHAGE ---
    try:
        response = llm_model.generate_content(system_prompt)
        answer = response.text
        
        if sources_used:
            answer += f"\n\n**Source(s) :** {', '.join(set(sources_used))}"
            
    except Exception as e:
        answer = f"Erreur lors de la génération de la réponse : {e}"

    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.chat_message("assistant").write(answer)