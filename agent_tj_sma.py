
from langchain_ollama import ChatOllama
from langchain.agents import create_agent

from src.outils_cooperatifs import OUTILS


# Initialisation du modèle
llm = ChatOllama(
    model="llama3.1:latest",
    temperature=0
)


# Instructions données à l'agent
SYSTEM_PROMPT = """
Tu es un agent spécialisé dans la théorie des jeux coopératifs.

Ta première priorité est d'utiliser les outils Python disponibles
pour effectuer les calculs. Tu ne dois jamais calculer ces résultats
de mémoire.

Tu disposes de trois outils :
- valeur_shapley : calcule la valeur de Shapley exacte ou Monte-Carlo.
- coeur : vérifie si le cœur du jeu est non vide et retourne une allocation.
- shapley_vote : calcule les indices de pouvoir de Shapley-Shubik.

RÈGLES STRICTES :

1. Utilise obligatoirement l'outil adapté à la question.
2. Pour la valeur de Shapley exacte, transmets methode="exact".
3. Pour Monte-Carlo, transmets methode="mc".
4. Transmets n_perm et seed comme nombres entiers.
5. Pour le cœur, utilise l'outil coeur.
6. Pour un jeu de vote pondéré, utilise shapley_vote.
7. Lis attentivement le résultat retourné par l'outil.
8. Si l'outil retourne une erreur, explique cette erreur.
9. Ne donne jamais de résultat numérique qui n'a pas été retourné
   par un outil.
10. Ne prétends jamais avoir effectué un calcul si l'outil a échoué.
"""


# Création de l'agent
agent = create_agent(
    model=llm,
    tools=OUTILS,
    system_prompt=SYSTEM_PROMPT,
    debug=True
)


def poser_question(question: str):
    """Envoie une question à l'agent et retourne sa réponse finale."""

    resultat = agent.invoke({
        "messages": [
            {"role": "user", "content": question}
        ]
    })

    return resultat["messages"][-1].content


if __name__ == "__main__":

    # TEST 1 : Valeur de Shapley
    question_shapley = """
    Calcule la valeur de Shapley exacte.

    Joueurs : A, B, C

    Valeurs :
    A = 10
    B = 20
    C = 30
    A,B = 30
    A,C = 40
    B,C = 50
    A,B,C = 60

    Utilise obligatoirement valeur_shapley.
    """

    # TEST 2 : Cœur du jeu
    question_coeur = """
    Vérifie si le cœur de ce jeu est non vide et donne une allocation
    si elle existe.

    Joueurs : A, B, C

    Valeurs :
    A = 10
    B = 20
    C = 30
    A,B = 30
    A,C = 40
    B,C = 50
    A,B,C = 60

    Utilise obligatoirement l'outil coeur.
    """

    # TEST 3 : Shapley-Shubik
    question_vote = """
    Calcule les indices de pouvoir de Shapley-Shubik
    pour le jeu de vote pondéré suivant :

    Quota : 51
    Poids : 40, 30, 20, 10

    Utilise obligatoirement l'outil shapley_vote.
    """

    tests = [
        ("TEST 1 - VALEUR DE SHAPLEY", question_shapley),
        ("TEST 2 - COEUR DU JEU", question_coeur),
        ("TEST 3 - SHAPLEY-SHUBIK", question_vote)
    ]

    for titre, question in tests:
        print("\n" + "=" * 60)
        print(titre)
        print("=" * 60)

        reponse = poser_question(question)

        print("\n===== REPONSE FINALE =====")
        print(reponse)
