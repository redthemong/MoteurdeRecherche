import indexation
import math

def construire_vecteur_tfidf_requete(tokens, idf):
    tf = {}
    for t in tokens:
        if(t in tf):
            tf[t]+=1
        else:
            tf[t]=1
    total= len(tokens)
    vecteur= {}
    for t, freq in tf.items():
        if(t in idf):
            vecteur[t]=(freq/total)*idf[t]
    return vecteur

