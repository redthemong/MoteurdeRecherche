import sys
import recherche
import interface as ui

def main():
    if len(sys.argv) < 3 or sys.argv[1] != "--corpus":
        print("Usage : python moteur.py --corpus ./corpus")
        return

    corpus_dir = sys.argv[2]
    index,tf,idf,lend,docs = ui.indexer_corpus(corpus_dir)

    while True:
        requete = input("\n> tapez votre requête, « :reindex » pour relancer l'indexation ou « :exit » pour quitter : ").strip()
        if requete == ":exit":
            print("Au revoir !")
            break
        elif requete == ":reindex":
            print("Reindexation demandée…")
            index,tf,idf,lend,docs = ui.indexer_corpus(corpus_dir)
        else:
            print(f"\n\n Recherche pour : {requete}")
            resultats=recherche.rechercher_vecteur(requete,tf,idf,corpus_dir,docs)
            if(not resultats):
                print("Aucun résultat trouvé.")
            else:
                ui.naviguer_pages(resultats,corpus_dir)

if __name__ == "__main__":
    main()
