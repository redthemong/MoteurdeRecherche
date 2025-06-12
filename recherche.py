import indexation
import math
import numpy as np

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

def score_cosinus(vect1,vect2):
    '''
    Le score cosinus de deux vecteurs A et B a n dimensions est donne par la relation suivante :
    
    Sim(A,B)=cos(theta)= (A * B)/ ||A|| * ||B||

    Le produit scalaire de A et B divise par le produit des normes de A et B   
    
    '''
    # les vecteurs seront represente sous forme de dictionnaires
    vocab = set(vect1.keys()).union(vect2.keys()) # union des cles pour former un unique espace vectoriel

    # Vecteur alignes sur le meme espace vectoriel
    v1=np.array([vect1.get(t, 0.0) for t in vocab]) 
    v2=np.array([vect2.get(t, 0.0) for t in vocab])

    produit_scalaire = np.dot(v1,v2)
    norme1 = np.linalg.norm(v1)
    norme2 = np.linalg.norm(v2)

    return produit_scalaire / (norme1 * norme2) if (norme1 * norme2) != 0.0 else 0.0
