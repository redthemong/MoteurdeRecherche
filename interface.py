import random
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

