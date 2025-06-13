import indexation as ix
import os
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

def rechercher(requete,tf,idf,corpus_dir):
    tokens=ix.tokeniser(requete) # tokenisation de la requete
    vecteur_requete=construire_vecteur_tfidf_requete(tokens,idf) 

    # On ignore les documents qui n'ont pas d'occurence du tout d'aucun mot-clef de la requete
    les_scores={}
    documents = set()
    for token in vecteur_requete:
        if(token in tf):
            documents.update(tf[token].keys())

    for doc in documents:
        vecteur_doc={}
        for token in tf:
            if(doc in tf[token]):
                vecteur_doc[token]=tf[token][doc]*idf.get(token,0) # Vecteur tf-idf pour chaque document 
        score= score_cosinus(vecteur_requete,vecteur_doc) # calcul de la similarite cosinus
        les_scores[doc]=score # score cosinus par doc
    resultats=sorted(les_scores.items(), key=lambda x: x[1], reverse=True) # tri des resultats (pertinence)
    
    resultats_scores_snippets=[]
    for doc, score in resultats[:10]:
        chemin = os.path.join(corpus_dir, doc)
        with open(chemin,'r',encoding='utf-8') as f:
            texte=f.read()
            snippet=generer_snippet(texte,tokens)
            resultats_scores_snippets.append((doc,score,snippet))
    return resultats_scores_snippets

def generer_snippet(contenu,tokens):
    contenu_nv=contenu.lower()
    for mot_clef in tokens:
        i=contenu_nv.find(mot_clef)
        if(i != -1):
            debut=max(0, i-30)
            fin=min(len(contenu),i+len(mot_clef)+30)
            return "... "+contenu[debut:fin].replace('\n',' ')+" ..."
    return "Pas d'extrait trouve"
