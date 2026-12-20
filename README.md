# SmartPurchase

**Classification binaire pour la prédiction d'achat**  
Bachelor Data & Intelligence Artificielle (DAIA) — EST Casablanca, 2026–2027

SmartPurchase étudie la prédiction d'une décision d'achat à partir de deux caractéristiques client : l'âge et le salaire estimé. Deux modèles supervisés sont évalués sur un même ensemble de test : **régression logistique** et **arbre de décision**.

## Projet

| Ressource | Lien |
|---|---|
| Analyse expérimentale collaborative | [Notebook Google Colab](https://colab.research.google.com/drive/1oYuMoGy0LVPUuPzlKYzyTQfn3JE1suW_) |
| Application interactive | [app.py](app.py) |
| Pipeline d'entraînement reproductible | [train_model.py](train_model.py) |
| Jeu de données | [Social_Network_Ads.csv](data/Social_Network_Ads.csv) |
| Notebook versionné | [Copy_of_My_SmartPurchase.ipynb](notebooks/Copy_of_My_SmartPurchase.ipynb) |
| Résultats | [metriques.csv](outputs/metriques.csv) |
| Vérifications automatisées | [tests/verifier.py](tests/verifier.py) |

**Notebook du groupe :** le fichier `notebooks/Copy_of_My_SmartPurchase.ipynb` a été importé depuis Colab le 20 décembre 2026. Une correction de l'ordre d'exécution des cellules a été appliquée dans la version GitHub. Le fichier `notebooks/SmartPurchase.ipynb` demeure une version antérieure du pipeline, utilisée par la suite de tests automatisés.

## Données

Jeu de données **Social Network Ads** : 400 observations, dont 257 non-achats et 143 achats.

| Variable | Description | Utilisation |
|---|---|---|
| `Age` | Âge | Variable explicative |
| `EstimatedSalary` | Salaire estimé | Variable explicative |
| `Purchased` | Décision d'achat (0 ou 1) | Variable cible |

`User ID` et `Gender` sont exclus de la modélisation. Aucune valeur manquante n'a été observée. La provenance primaire des observations, la devise et la période du salaire ne sont pas documentées ; l'affichage annuel en USD dans l'application est une hypothèse de démonstration.

**Sources :** [Social Network Ads — dépôt public](https://github.com/dsrscientist/dataset1/blob/master/Social_Network_Ads.csv) ; [jeu de données Kaggle utilisé dans Colab](https://www.kaggle.com/datasets/rakeshrau/social-network-ads).

## Méthodologie

1. Analyse exploratoire et vérifications d'intégrité des données.
2. Séparation stratifiée : 80 % entraînement (320 observations), 20 % test (80 observations) ; `random_state=42`.
3. Standardisation des variables pour la régression logistique, ajustée uniquement sur l'ensemble d'entraînement.
4. Entraînement d'une régression logistique et d'un arbre de décision de profondeur maximale 3.
5. Évaluation sur le même ensemble de test : matrices de confusion, accuracy, precision, recall, specificity et F1-score.

## Résultats expérimentaux

Les résultats suivants correspondent à l'implémentation Python versionnée dans le dépôt.

| Indicateur | Régression logistique | Arbre de décision |
|---|---:|---:|
| Accuracy | 83,75 % | **88,75 %** |
| Precision | **86,36 %** | 81,25 % |
| Recall | 65,52 % | **89,66 %** |
| Specificity | **94,12 %** | 88,24 % |
| F1-score | 74,51 % | **85,25 %** |
| Matrice (VN, FP, FN, VP) | (48, 3, 10, 19) | (45, 6, 3, 26) |

L'arbre de décision identifie 26 des 29 achats de l'ensemble de test, contre 19 pour la régression logistique, avec davantage de faux positifs (6 contre 3). Il est retenu pour sa meilleure sensibilité et son F1-score dans cette expérience.

**Limites :** échantillon réduit, deux variables explicatives et une seule séparation entraînement/test. La généralisation nécessite une évaluation sur des observations indépendantes.

## Exécution

**Environnement recommandé :** Python 3.12.

```bash
git clone https://github.com/MOUSTAID-Youssef/SmartPurchase.git
cd SmartPurchase
python -m venv .venv
```

Sous Windows (PowerShell) :

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Sous Linux / macOS, utiliser `.venv/bin/python` à la place de `.\.venv\Scripts\python.exe` (et `python3 -m venv .venv` selon l'installation).

L'application Streamlit comporte quatre sections : **Prédiction**, **Résultats**, **Données** et **Arbre**. Une démonstration statique est également disponible dans [Demo_hors_ligne.html](Demo_hors_ligne.html).

**Recalcul des modèles et des résultats :**

```bash
python train_model.py
```

**Suite de vérification :**

```bash
python -m pip install nbclient ipykernel
python tests/verifier.py
```

L'intégration continue est disponible dans [GitHub Actions](https://github.com/MOUSTAID-Youssef/SmartPurchase/actions). Elle vérifie le pipeline Python et le notebook historique `notebooks/SmartPurchase.ipynb` ; ce contrôle ne constitue pas une validation du nouveau notebook.

## Organisation

```text
SmartPurchase/
├── app.py
├── train_model.py
├── requirements.txt
├── data/
│   └── Social_Network_Ads.csv
├── notebooks/
│   ├── Copy_of_My_SmartPurchase.ipynb
│   └── SmartPurchase.ipynb
├── outputs/
│   ├── metriques.csv
│   └── predictions_test.csv
├── tests/
│   └── verifier.py
└── Demo_hors_ligne.html
```

**Projet de groupe — EST Casablanca, Bachelor DAIA TA.**
