import os
import indexation
import time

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
    index, tf, idf, lend, docs= indexation.construire_index(corpus_dir)
    duree = time.time() - debut
    print(f"> indexation terminée : {lend} documents indexés en {duree:.3f} s.")

    ''' Affichage de test
    print("\n Extrait TF-IDF (5 mots) :")
    count = 0
    echantillon=random.sample(list(index.keys()),min(5, len(index)))
    for mot in echantillon:
        print(f"  MOT :{mot}")
        print(f"  TF  : {tf[mot]}")
        print(f"  IDF : {idf[mot]:.3f}")
        count += 1
        if count >= 5:
            break '''

    return index, tf, idf, lend, docs

def afficher_resultats(res,page,corpus_dir):
    start_index= page*10
    end_index= start_index + 10
    page_res = res[start_index:end_index]

    print(f"\n\nResultats pour votre recherche (page {page+1}/{(len(res)//10)+1}) :\n")

    for i, (doc,score,snippet) in enumerate(page_res, start=start_index+1):
        chemin = os.path.join(corpus_dir, doc)
        print(f"\t{i}) "+ doc + f" --> Score cosinus : {score:.3f}")
        print(" *************** ")
        print(" *** Snippet *** :  " + snippet)
        print(" *************** ")
        print("|^|^|^|^| Chemin vers le fichier |^|^|^|^| : "+chemin+"\n")

def naviguer_pages(res,corpus_dir):
    page=0
    total_pages=(len(res))//10 + 1

    while True:
        if(page==0):
            print("\n Voici les resultats les plus pertinents :\n")
        afficher_resultats(res,page,corpus_dir)
        if (total_pages <=1):
            print("Appuyez sur [q] pour revenir à la recherche.")
        else:
            print(f"\nCommandes : [n] Page suivante | [p] Page précédente | [q] Quitter")
            if(page==0):
                print("(Début des résultats)")
            if(page==total_pages-1):
                print("(Fin des résultats)")
        choix=input("\n> ").strip().lower()
        if(choix == 'n' and page < total_pages-1):
            page+=1
        elif(choix =='p' and page > 0):
            page-=1
        elif(choix == 'q'):
            break
        else:
            print("Commande non valide ou fin des résultats")
            break
