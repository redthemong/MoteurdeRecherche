import sys
import recherche
import os
import interface as ui

def main():
    if len(sys.argv) < 3 or sys.argv[1] != "--corpus":
        print("Usage : python moteur.py --corpus ./corpus")
        return

    corpus_dir = sys.argv[2]
    index,tf,idf,lend,docs = ui.indexer_corpus(corpus_dir)

    while True:
        requete = input("\n> tapez votre requête, « :reindex » pour relancer l'indexation ou « :exit » pour quitter  : ").strip()
        if requete == ":exit":
            print("Au revoir !")
            break
        elif requete == ":reindex":
            print("Reindexation demandée…")
            index = ui.indexer_corpus(corpus_dir)
        else:
            print(f"\n\n Recherche pour : {requete}")
            resultats=recherche.rechercher_vecteur(requete,tf,idf,corpus_dir,docs)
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
