"""Essais S4 : agent llama3.1 (Ollama) sur 4 questions, plusieurs essais chacune.
Resultats REELS (vrai modele) ecrits dans docs/resultats_agent_s4.md
Usage : python essais_s4.py      (3 essais par question)
        python essais_s4.py 1    (1 essai, pour tester vite)
"""
import json
import sys
import time

from langchain.agents import create_agent
from langchain_ollama import ChatOllama

from src.outils_cooperatifs import OUTILS

MODELE = "llama3.1"
TEMPERATURE = 0.7
ESSAIS = int(sys.argv[1]) if len(sys.argv) > 1 else 3

SYSTEM_PROMPT = (
    "Tu es un assistant de theorie des jeux cooperatifs. "
    "Consigne n°1 : pour tout calcul, tu dois appeler un outil, "
    "sans jamais inventer de resultat. "
    "N'envoie pas les parametres optionnels que l'on ne te demande pas."
)

JEU_COURS = ("Joueurs : A, B, C\n"
             "Valeurs : A = 0 ; B = 0 ; C = 0 ; A,B = 60 ; A,C = 60 ; "
             "B,C = 0 ; A,B,C = 90")
JEU_MAJORITE = ("Joueurs : A, B, C\n"
                "Valeurs : A = 0 ; B = 0 ; C = 0 ; A,B = 1 ; A,C = 1 ; "
                "B,C = 1 ; A,B,C = 1")


# ---------- Analyse de ce que l'agent a fait ----------
def appels_et_sorties(resultat):
    appels, sorties = [], []
    for m in resultat["messages"]:
        for tc in getattr(m, "tool_calls", None) or []:
            appels.append(tc)
        if getattr(m, "type", "") == "tool":
            try:
                sorties.append((m.name, json.loads(m.content)))
            except (ValueError, TypeError):
                sorties.append((m.name, {"brut": str(m.content)}))
    return appels, sorties


def sortie(sorties, nom):
    for n, d in sorties:
        if n == nom and isinstance(d, dict) and "erreur" not in d and "brut" not in d:
            return d
    return None


def ok_shapley_cours(appels, sorties):
    d = sortie(sorties, "valeur_shapley")
    if not d or "shapley" not in d:
        return False
    s = d["shapley"]
    return all(abs(s.get(k, -999) - x) < 1e-3 for k, x in (("A", 50), ("B", 20), ("C", 20)))


def ok_coeur_cours(appels, sorties):
    d = sortie(sorties, "coeur")
    if not d or d.get("coeur_vide") is not False or not d.get("allocation"):
        return False
    x = d["allocation"]
    try:
        return (abs(sum(x.values()) - 90) < 1e-3
                and x["A"] + x["B"] >= 60 - 1e-3
                and x["A"] + x["C"] >= 60 - 1e-3)
    except KeyError:
        return False


def ok_coeur_vide(appels, sorties):
    d = sortie(sorties, "coeur")
    return bool(d) and d.get("coeur_vide") is True


def ok_mc(appels, sorties):
    methode_mc = any(
        a["name"] == "valeur_shapley"
        and str(a["args"].get("methode", "")).lower() in ("mc", "monte-carlo", "montecarlo")
        for a in appels)
    d = sortie(sorties, "valeur_shapley")
    if not methode_mc or not d or "erreur_standard" not in d:
        return False
    return abs(d["shapley"].get("A", -999) - 50) < 3


QUESTIONS = [
    {"nom": "1. Shapley du jeu du cours (attendu 50/20/20)", "outil": "valeur_shapley",
     "verif": ok_shapley_cours,
     "texte": "Calcule la valeur de Shapley exacte.\n" + JEU_COURS
              + "\nUtilise obligatoirement valeur_shapley."},
    {"nom": "2. Coeur du jeu du cours (non vide)", "outil": "coeur",
     "verif": ok_coeur_cours,
     "texte": "Verifie si le coeur de ce jeu est non vide et donne une allocation.\n"
              + JEU_COURS + "\nUtilise obligatoirement l'outil coeur."},
    {"nom": "3. Coeur vide (majorite simple)", "outil": "coeur",
     "verif": ok_coeur_vide,
     "texte": "Verifie si le coeur de ce jeu est vide.\n" + JEU_MAJORITE
              + "\nUtilise obligatoirement l'outil coeur."},
    {"nom": "4. Shapley Monte-Carlo (methode mc)", "outil": "valeur_shapley",
     "verif": ok_mc,
     "texte": "Calcule la valeur de Shapley de ce jeu avec la methode Monte-Carlo "
              "(methode = mc), 5000 permutations, graine 1.\n" + JEU_COURS
              + "\nUtilise obligatoirement valeur_shapley."},
]


def main():
    modele = ChatOllama(model=MODELE, temperature=TEMPERATURE)
    agent = create_agent(modele, tools=OUTILS, system_prompt=SYSTEM_PROMPT)
    bilan = []

    for q in QUESTIONS:
        print("\n" + "=" * 70)
        print(q["nom"])
        print("=" * 70, flush=True)
        n_outil = n_juste = 0
        for essai in range(1, ESSAIS + 1):
            debut = time.time()
            try:
                res = agent.invoke({"messages": [{"role": "user", "content": q["texte"]}]})
                appels, sorties = appels_et_sorties(res)
                reponse = res["messages"][-1].content
            except Exception as e:  # on garde l'echec dans les resultats
                appels, sorties, reponse = [], [], f"ERREUR : {e}"
            duree = time.time() - debut
            outil_ok = any(a["name"] == q["outil"] for a in appels)
            juste = q["verif"](appels, sorties)
            n_outil += outil_ok
            n_juste += juste
            print(f"\n--- Essai {essai}/{ESSAIS} ({duree:.0f} s) ---")
            for a in appels:
                print("APPEL OUTIL :", a["name"], a["args"])
            for n, d in sorties:
                print("RESULTAT OUTIL :", n, d)
            print("REPONSE FINALE :", reponse)
            print("Outil attendu appele :", outil_ok, "| Resultat juste :", juste, flush=True)
        bilan.append((q["nom"], n_outil, n_juste))

    print("\n" + "=" * 70)
    print(f"BILAN ({MODELE}, temperature {TEMPERATURE}, {ESSAIS} essais par question)")
    print("=" * 70)
    for nom, a, b in bilan:
        print(f"{nom:50s} outil appele {a}/{ESSAIS} | resultat juste {b}/{ESSAIS}")

    with open("docs/resultats_agent_s4.md", "w", encoding="utf-8") as f:
        f.write(f"# Resultats de l'agent avec Ollama (vrai modele : {MODELE})\n\n")
        f.write(f"Temperature {TEMPERATURE}, {ESSAIS} essais par question. "
                "Resultats reels, pas ceux du faux modele (scripte).\n\n")
        f.write("| Question | Outil attendu appele | Resultat juste |\n|---|---|---|\n")
        for nom, a, b in bilan:
            f.write(f"| {nom} | {a}/{ESSAIS} | {b}/{ESSAIS} |\n")
    print("\nTableau ecrit dans docs/resultats_agent_s4.md")


if __name__ == "__main__":
    main()