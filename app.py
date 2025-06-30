from flask import Flask, request, render_template
import indexation
import recherche
import os
from textblob import TextBlob

app = Flask(__name__)  

corpus_dir = "./corpus"
index, tf, idf,lend,docs = indexation.construire_index(corpus_dir)

@app.route('/', methods=['GET', 'POST'])
def home():
    results = []
    query = ''
    correction = ''
    page=request.args.get('page', 0,type=int)
    nb_res=10
    total_page=0

    if request.method == 'POST':
        query = request.form['query'] 
    else:
        query=request.args.get('query','')

    if query:
        correction = str(TextBlob(query).correct())
        print(f"Requête reçue : {query}")

        if correction.lower() != query.lower():
            print(f"Suggestion : {correction}")
        
        results = recherche.rechercher_vecteur(query, tf, idf, corpus_dir,docs)

        pagination=results[page*nb_res : (page+1)*nb_res]
        total_page=(len(results)+nb_res-1)//nb_res


        return render_template('index.html',results=pagination,allresults=results,query=query,correction=correction,page_courante=page,total_page=total_page)

    return render_template('index.html', results=[], query='', correction=correction,current_page=0,total_page=0)

if __name__ == "__main__":
    app.run(debug=True)
