# SmartPurchase — Prédiction d'achat par Machine Learning

**Projet académique · Bachelor Data & Intelligence Artificielle (DAIA), Temps Aménagé · EST Casablanca · 2026–2027**

SmartPurchase cherche à répondre à une question simple : **peut-on prédire si un client va acheter un produit à partir de son âge et de son salaire estimé ?** Nous comparons deux algorithmes de **classification binaire supervisée** : la régression logistique et l'arbre de décision.

> **Pour le professeur — commencer ici :** [ouvrir le notebook Google Colab mis à jour par le groupe](https://colab.research.google.com/drive/1oYuMoGy0LVPUuPzlKYzyTQfn3JE1suW_). Le Colab est le notebook collaboratif actif. Le fichier `notebooks/SmartPurchase.ipynb` dans ce dépôt est une version reproductible plus ancienne : il ne doit **pas** être présenté comme une copie synchronisée des dernières modifications du Colab.

## Parcours de découverte

| Ressource | Utilité |
|---|---|
| [Notebook du groupe (Colab)](https://colab.research.google.com/drive/1oYuMoGy0LVPUuPzlKYzyTQfn3JE1suW_) | Analyse et entraînement, version collaborative actuelle |
| [Application Streamlit](app.py) | Tester une prédiction et consulter les résultats |
| [Entraînement Python](train_model.py) | Reproduire les modèles et leurs métriques |
| [Dataset CSV](data/Social_Network_Ads.csv) | Les 400 observations utilisées |
| [Notebook du dépôt](notebooks/SmartPurchase.ipynb) | Version reproductible archivée dans GitHub |
| [Résultats](outputs/metriques.csv) | Métriques calculées sur le jeu de test |
| [Tests](tests/verifier.py) | Contrôles de reproductibilité de la version GitHub |

## Données et problème

Le fichier **Social Network Ads** contient **400 clients** : **257 non-acheteurs (0)** et **143 acheteurs (1)**. Le projet utilise seulement deux variables explicatives :

- `Age` : âge du client ;
- `EstimatedSalary` : salaire estimé ;
- `Purchased` : cible à prédire, **0 = non-achat**, **1 = achat**.

Les champs `User ID` et `Gender` sont présents dans le fichier d'origine mais exclus de la prédiction. Aucun champ n'est manquant et les 400 identifiants sont distincts. La provenance précise des observations, leur caractère réel ou simulé, ainsi que l'unité du salaire ne sont pas documentés. L'indication **« salaire annuel en USD »** utilisée dans la démonstration est une **hypothèse**, pas un fait garanti par la source.

Source du CSV fourni dans GitHub : [dsrscientist/dataset1 — Social_Network_Ads.csv](https://github.com/dsrscientist/dataset1/blob/master/Social_Network_Ads.csv). Le Colab collaboratif peut télécharger le jeu de données via KaggleHub.

## Méthodologie

1. **Explorer et contrôler** les données : dimensions, valeurs manquantes, doublons, types et cohérence des valeurs.
2. **Séparer les données** en **320 profils d'entraînement (80 %)** et **80 profils de test (20 %)**, avec stratification et `random_state=42`.
3. **Standardiser** l'âge et le salaire pour la régression logistique, en ajustant le `StandardScaler` uniquement sur l'entraînement.
4. **Entraîner deux modèles** : `LogisticRegression()` et `DecisionTreeClassifier(max_depth=3, random_state=42)`.
5. **Prédire** les classes et les probabilités sur les mêmes 80 profils de test.
6. **Évaluer** les résultats via la matrice de confusion, l'accuracy, la precision, le recall, la specificity et le F1-score.

Les scores ci-dessous sont ceux de la **version Python reproductible du dépôt**. Le Colab collaboratif affiche Accuracy, Precision, Recall et Specificity ; ses résultats observés sur la même séparation correspondent à ces quatre métriques.

## Résultats sur 80 profils de test

| Indicateur | Régression logistique | Arbre de décision |
|---|---:|---:|
| **Accuracy** | 83,75 % | **88,75 %** |
| **Precision** | **86,36 %** | 81,25 % |
| **Recall** | 65,52 % | **89,66 %** |
| **Specificity** | **94,12 %** | 88,24 % |
| **F1-score** (script GitHub) | 74,51 % | **85,25 %** |
| **VN / FP / FN / VP** | 48 / 3 / 10 / 19 | 45 / 6 / 3 / 26 |

**Conclusion :** pour retrouver davantage d'acheteurs potentiels, nous retenons **l'arbre de décision** : il identifie **26 acheteurs sur 29**, contre 19 pour la régression logistique. Il génère toutefois 6 faux positifs contre 3. Ce résultat dépend des 80 profils testés et **ne garantit pas** les performances sur de nouveaux clients.

## Lancer l'application localement

**Prérequis :** Python 3.12 et une connexion Internet pour installer les dépendances lors du premier lancement.

```bash
git clone https://github.com/MOUSTAID-Youssef/SmartPurchase.git
cd SmartPurchase
python -m venv .venv
```

**Windows (PowerShell) :**

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**macOS / Linux :** remplacer les deux occurrences de `.\.venv\Scripts\python.exe` par `.venv/bin/python` (créer l'environnement avec `python3 -m venv .venv` si nécessaire).

L'application s'ouvre généralement sur **http://localhost:8501**. Quatre onglets sont disponibles : **Prédiction**, **Résultats**, **Données** et **Arbre**.

Pour une démonstration sans Python ni réseau, ouvrir `Demo_hors_ligne.html` ; cette page de secours présente les résultats enregistrés et n'entraîne pas de nouveau modèle.

### Reproduire les résultats

```bash
python train_model.py
```

Cette commande entraîne les deux modèles et écrit `outputs/metriques.csv` et `outputs/predictions_test.csv`. Pour contrôler la version GitHub avec les tests facultatifs :

```bash
python -m pip install nbclient ipykernel
python tests/verifier.py
```

Le test vérifie aussi le notebook **versionné dans GitHub**, pas le contenu en temps réel du Colab collaboratif. Les contrôles GitHub Actions sont disponibles dans [Actions](https://github.com/MOUSTAID-Youssef/SmartPurchase/actions).

## Reproduire le notebook du groupe sur Colab

1. Ouvrir [le Colab collaboratif](https://colab.research.google.com/drive/1oYuMoGy0LVPUuPzlKYzyTQfn3JE1suW_).
2. Vérifier que les droits de partage permettent au professeur d'y accéder, idéalement en lecture seule.
3. Choisir **Exécution → Tout exécuter** si un nouveau calcul est souhaité. Le Colab télécharge les données depuis KaggleHub et utilise notamment Pandas, Scikit-learn et Matplotlib.
4. Si des modifications sont apportées après ce dépôt, exporter le notebook depuis **Fichier → Télécharger → Télécharger le fichier .ipynb** puis remplacer `notebooks/SmartPurchase.ipynb` via un commit GitHub **après avoir vérifié les dépendances et tests**. Les deux versions ne se synchronisent pas automatiquement.

**Remarque sur uv :** l'installation de `uv` figure dans le Colab du groupe, mais le code actuel installe seulement l'outil et n'en dépend pas pour entraîner les modèles. uv n'est donc pas requis pour lancer l'application de ce dépôt.

## Limites et transparence

- Seulement deux variables explicatives et un jeu de données de taille modeste.
- Une unique séparation entraînement/test ; résultats à confirmer par d'autres validations ou données indépendantes.
- La période et la devise du salaire ne sont pas certifiées.
- Le dépôt ne fournit pas d'API de prédiction en ligne : l'interface est une démonstration Streamlit et le HTML est une solution hors ligne de secours.
- **L'accès au notebook Colab nécessite que son partage Google Drive soit autorisé pour le professeur.**

---

**Travail de groupe — EST Casablanca, DAIA TA (2026–2027).** Projet préparé et présenté par les membres du groupe SmartPurchase.
