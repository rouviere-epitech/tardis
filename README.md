# TARDIS - Retards SNCF

TARDIS est un projet Python de data analyse applique aux retards de trains SNCF.
L'objectif est de nettoyer un historique de circulation, explorer les tendances de
retard, entrainer un modele de regression, puis exposer les resultats dans un
dashboard Streamlit.

Le sujet demande quatre livrables principaux :

- `tardis_eda.ipynb` : chargement, nettoyage, exploration et creation de
  `cleaned_dataset.csv`
- `tardis_model.ipynb` : entrainement, comparaison, tuning et sauvegarde du modele
- `model.joblib` : artefact charge par le dashboard
- `tardis_dashboard.py` : application Streamlit interactive

## Prerequis

- Python 3.11 recommande
- `dataset.csv` place a la racine du projet
- Les dependances listees dans `requirements.txt`

## Installation

```bash
python3 -m venv mon_env
source mon_env/bin/activate
pip install -r requirements.txt
```

Si vous utilisez deja l'environnement fourni dans ce depot :

```bash
source mon_env/bin/activate
```

## Donnees

Pendant les tests automatises, le fichier brut est attendu sous le nom
`dataset.csv`. Il doit etre place a la racine du depot, au meme niveau que les
notebooks.

Le notebook EDA produit ensuite :

```text
cleaned_dataset.csv
```

Ce fichier nettoye est utilise par le notebook modele et par le dashboard.

## Workflow

1. Ouvrir et executer `tardis_eda.ipynb`
   - charge `dataset.csv`
   - inspecte la structure, les valeurs manquantes et les doublons
   - convertit les types
   - borne les retards negatifs, cree les features mensuelles, les taux et les
     categories de retard
   - ajoute des indicateurs temporels adaptes au fichier mensuel
     (`period_start_weekday`, `is_peak_travel_month`)
   - sauvegarde `cleaned_dataset.csv`

2. Ouvrir et executer `tardis_model.ipynb`
   - charge `cleaned_dataset.csv`
   - selectionne les features sans reutiliser directement la cible ni les causes
     de retard connues apres coup
   - encode les variables categorielles
   - utilise un split chronologique 80/20 pour tester sur les periodes recentes
   - compare une baseline, une regression lineaire et deux modeles a arbres
   - applique un tuning sur Gradient Boosting
   - sauvegarde `model.joblib`

3. Lancer le dashboard Streamlit

```bash
streamlit run tardis_dashboard.py
```

Le dashboard affiche :

- un panneau de statistiques globales
- une visualisation de distribution des retards avec filtres dynamiques
- une evolution mensuelle, une heatmap de correlations et une interface de
  prediction chargeant `model.joblib`
- un export CSV des donnees filtrees et une comparaison de deux scenarios de
  prediction
- une page de documentation projet

## Bonus IA

Une version bonus est disponible dans :

```bash
streamlit run bonus/tardis_dashboard_bonus.py
```

Elle ajoute une page de conseils voyageurs. Si `OPENAI_API_KEY` est definie,
elle peut interroger l'API OpenAI ; sinon un texte local de secours est affiche.

### Configurer `OPENAI_API_KEY`

Pour activer les conseils generes par l'API OpenAI, il faut exporter votre cle
dans le terminal avant de lancer le dashboard bonus :

```bash
export OPENAI_API_KEY="votre-cle-openai"
streamlit run bonus/tardis_dashboard_bonus.py
```

Cette commande rend la cle disponible uniquement dans le terminal courant. Pour
la conserver entre plusieurs sessions, ajoutez l'export dans le fichier de
configuration de votre shell.

Si vous utilisez `zsh` :

```bash
echo 'export OPENAI_API_KEY="votre-cle-openai"' >> ~/.zshrc
source ~/.zshrc
```

Si vous utilisez `bash` :

```bash
echo 'export OPENAI_API_KEY="votre-cle-openai"' >> ~/.bashrc
source ~/.bashrc
```

Vous pouvez verifier que la variable est bien chargee avec :

```bash
echo $OPENAI_API_KEY
```

Ne committez jamais votre cle API dans le depot. Elle doit rester dans une
variable d'environnement locale, pas dans le code ni dans un notebook.

## Arborescence utile

```text
.
├── dataset.csv                 # Donnees brutes attendues a la racine
├── cleaned_dataset.csv         # Donnees nettoyees produites par l'EDA
├── model.joblib                # Modele final sauvegarde
├── requirements.txt            # Dependances Python
├── tardis_eda.ipynb            # Nettoyage, EDA, visualisations
├── tardis_model.ipynb          # Entrainement et selection du modele
├── tardis_dashboard.py         # Dashboard Streamlit principal
└── bonus/                      # Extensions bonus IA
```

## Qualite code

Le sujet demande un formatage avec Ruff. Les commandes utiles sont :

```bash
ruff format .
ruff check .
```

## Notes methodologiques

- La cible de prediction est `Average delay of all trains at arrival`.
- Les variables textuelles comme les gares et le service sont encodees en
  one-hot encoding avant l'entrainement.
- Le modele principal reste volontairement simple : il utilise la periode
  mensuelle, les gares, le service, des indicateurs de mois/debut de periode, le
  temps de trajet moyen et le volume de trains prevus. Les causes de retard et
  les taux calcules apres observation ne sont pas utilises comme entrees de
  prediction.
- Les performances sont comparees avec RMSE, MAE et R2.
- Le test set correspond aux periodes les plus recentes du dataset, afin de
  simuler une prediction future plus realiste qu'un split aleatoire.
- Le dashboard reconstruit le meme vecteur de features que celui utilise a
  l'entrainement grace a la liste `feature_columns` sauvegardee dans
  `model.joblib`.
