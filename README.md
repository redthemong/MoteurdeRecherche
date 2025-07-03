# Moteur de recherche (TF-IDF / similarité cosinus)

## Description

Ce projet Python implémente un moteur de recherche utilisant **TF-IDF** et la **similarité cosinus**.  

Ce projet est compatible avec **Windows, Linux et macOS**, et s'exécute en ligne de commande, sans besoin d'un éditeur spécifique.
On vous explique pas à pas quoi faire :

---

## Prérequis 

### Avoir **Python** installé et **Git** installé

1. Avoir l'interpréteur Python  (`python` ou `python3`)
2. Le gestionnaire de paquets `pip`
3. Le module `venv` (pour créer un environnement virtuel )

#### Vérification

``` bash
python --version      # ou python3 --version
pip --version         # ou pip3 --version
```
- Vérifier si Git est installé :  
  ```bash
  git --version

## Installation et lancement

### 1) Installer et lancer le projet

``` bash
git clone https://github.com/redthemong/MoteurdeRecherche.git
cd MoteurdeRecherche
```

### 2) Créer l'environnement virtuel

``` bash
python -m venv venv
```

### 3) Activer l'environnement virtuel

- **Linux/macOS** :
  
``` bash
source venv/bin/activate
```

- **Windows (PowerShell)** :
  
```powershell
venv\Scripts\Activate.ps1
```

### 4) Installer les dépendances

``` bash
pip install -r requirements.txt     # ou pip3 install -r requirements.txt
```
---

### 5) Lancer l'application 

#### Version terminal

``` bash
python moteur.py --corpus ./corpus
```
#### Version web avec Flask

``` bash
python app.py
```
Ensuite :

- Une fois lancé, ouvrez le lien Flask affiché dans le terminal (Ctrl + clic).
- Pour arrêter le serveur : `Ctrl + C` dans le terminal

---

### 6) Désactiver l'environnement virtuel

``` bash
deactivate
```




