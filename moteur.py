import time
import sys
import indexation
import recherche
import os
import random

def afficher_extrait_index(index, max_mots=10):
    print("\n Extrait de l'index inversé (10 mots max) :")
    count = 0
    for mot, docs in index.items():
        print(f"{mot} : {docs}")
        count += 1
        if count >= max_mots:
            break
def indexer_corpus(corpus_dir):
    print("> indexation en cours…")
    debut = time.time()
    index, tf, idf = indexation.construire_index(corpus_dir)
    duree = time.time() - debut
    print(f"> indexation terminée : {len(index)} mots indexés en {duree:.3f} s.")

    # Affichage de test
    print("\n Extrait TF-IDF (5 mots) :")
    count = 0
    echantillon=random.sample(list(index.keys()),min(5, len(index)))
    for mot in echantillon:
        print(f"  MOT :{mot}")
        print(f"  TF  : {tf[mot]}")
        print(f"  IDF : {idf[mot]:.3f}")
        count += 1
        if count >= 5:
            break

    return index, tf, idf

def main():
    if len(sys.argv) < 3 or sys.argv[1] != "--corpus":
        print("Usage : python moteur.py --corpus ./corpus")
        return

    corpus_dir = sys.argv[2]
    index,tf,idf = indexer_corpus(corpus_dir)

    while True:
        requete = input("\n> tapez votre requête, ou « :exit » pour quitter : ").strip()
        if requete == ":exit":
            print("Au revoir !")
            break
        elif requete == ":reindex":
            print("Reindexation demandée…")
            index = indexer_corpus(corpus_dir)
        else:
            print(f"(Simulation) Recherche pour : {requete}")
            resultats=recherche.rechercher(requete,tf,idf,corpus_dir)
            print("\n Voici les resultats les plus pertinents :\n")
            i=1
            for doc, score, snippet in resultats[:10]:
                chemin = os.path.join(corpus_dir, doc)
                print(f"\t{i}) "+ doc + f" --> Score cosinus : {score:.3f}")
                print(" *************** ")
                print(" *** Snippet *** :  " + snippet)
                print(" *************** ")
                print("|^|^|^|^| Chemin vers le fichier |^|^|^|^| : "+chemin+"\n")
                i+=1
                
if __name__ == "__main__":
    main()
