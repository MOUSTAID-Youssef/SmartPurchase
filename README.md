# SmartPurchase

Projet de Machine Learning du Bachelor DAIA TA, EST Casablanca, 2026-2027.

Peut-on repérer les acheteurs à partir de l’âge et du salaire estimé ? Nous comparons une régression logistique et un arbre de décision sur le même test. La classe 1 signifie achat.

## Avant la soutenance

1. Décompresser l’archive entière. Ouvrir `documents/Revision_2_pages.pdf` et vérifier les noms, le professeur et la date dans `presentation/SmartPurchase.pptx`. Après modification, réexporter les diapositives en PDF.
2. Essayer l’application la veille avec Internet. Sous Windows, double-cliquer sur `Lancer_Windows.cmd` si la commande `python` est disponible. Le premier lancement crée un environnement .venv dans ce dossier et installe les quatre bibliothèques. Ensuite, le CSV local suffit.
3. Ouvrir le notebook exécuté dans [Google Colab](https://colab.research.google.com/). Choisir **Fichier**, **Importer le notebook** puis sélectionner `notebooks/SmartPurchase.ipynb`. Les sorties enregistrées restent consultables. Pour les recalculer, choisir **Exécution**, puis **Tout exécuter**. Le notebook charge la copie publique si le CSV local manque. Si le réseau bloque GitHub, importer le CSV fourni sous son nom exact via le panneau Fichiers avant de relancer.
4. Répéter avec les quatre pages du script oral. Pour une panne de réseau ou de Python, ouvrir `Demo_hors_ligne.html` par double-clic dans un navigateur. Cette version de secours présente les résultats déjà calculés sur 80 cas. Elle ne permet pas une nouvelle saisie.

Le dépôt GitHub est destiné à exécuter et déployer le code. L’archive du groupe contient aussi les documents de soutenance, le PowerPoint et les graphiques.

## Démarrage manuel sous Windows

La vérification automatisée utilise Python 3.12. Dans le dossier du projet, ouvrir un terminal. Les deux premières commandes ne sont nécessaires qu’à la première installation.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address=127.0.0.1
```

Garder la fenêtre ouverte. Si le navigateur ne s’ouvre pas, aller sur http://127.0.0.1:8501 ou l’adresse affichée. Utiliser Ctrl+C pour arrêter. Sur macOS ou Linux, utiliser python3 pour créer l’environnement, puis .venv/bin/python pour les commandes suivantes.

Pour recalculer les deux CSV dans outputs sans ouvrir l’interface, lancer `.\.venv\Scripts\python.exe train_model.py`. Le notebook régénère également les six figures.

## Démonstration

Dans **Prédiction**, saisir les chiffres sans séparateur et cliquer sur **Comparer les prédictions**. Les bornes du train vont de 18 à 60 ans et de 15 000 à 150 000 $ par an (hypothèse). La probabilité affichée est toujours celle d’un achat.

| Index du CSV (départ à 0) | Âge | Salaire annuel (USD) | Régression | Arbre | Réalité |
|---|---:|---:|---:|---:|---|
| 97 | 28 | 123 000 | 24,46 % | 87,80 % | Achat |
| 209 | 46 | 22 000 | 25,79 % | 100,00 % | Non-achat |
| 1 | 35 | 20 000 | 3,30 % | 0,00 % | Non-achat |

Montrer l’onglet **Arbre**. Le deuxième exemple arrive dans une feuille qui contient 27 achats parmi 27 profils d’entraînement. Ce taux ne garantit jamais la réponse d’un nouveau client. L’onglet **Résultats** présente les indicateurs et les matrices. **Données** décrit la source et les variables.

## Données et méthode

[Social Network Ads, copie de dsrscientist/dataset1](https://github.com/dsrscientist/dataset1/blob/master/Social_Network_Ads.csv) · [CSV brut](https://raw.githubusercontent.com/dsrscientist/dataset1/master/Social_Network_Ads.csv)

La copie publique consultée le 15 décembre 2026 correspond octet par octet à `data/Social_Network_Ads.csv`. Empreinte SHA-256 de l’original dans l’archive `0904954f013068b32ce10606bb26ef45da020732cdd48d0f1d61f4bcc14b3742`. La méthode de collecte, l’auteur initial, le caractère réel ou simulé des observations, la devise et la période du salaire restent inconnus. Pour la démonstration, nous supposons des salaires annuels en USD, sans conversion ni changement des valeurs.

| Champ | Sens et rôle |
|---|---|
| User ID | Identifiant utilisé pour examiner les doublons |
| Gender | Genre indiqué dans le fichier, exclu du modèle |
| Age | Âge en années, entrée 1 |
| EstimatedSalary | Salaire annuel estimé (USD, hypothèse), entrée 2 |
| Purchased | Cible, 0 sans achat et 1 avec achat |

Il y a 257 non-achats et 143 achats. Aucune valeur ne manque. Les 400 identifiants sont distincts. Les 33 répétitions du triplet âge, salaire et achat ne justifient aucune suppression. Les contrôles de cohérence de l’âge, du salaire et de la cible ne révèlent aucune anomalie. Aucun profil n’a été ajouté ni retiré.

Le tirage stratifié (random_state=42) donne 320 profils d’entraînement dont 114 achats et 80 profils de test dont 29 achats. Le StandardScaler apprend uniquement sur X_train. La régression logistique reçoit les deux colonnes standardisées. L’arbre reçoit les valeurs brutes et pose au maximum trois questions par chemin. Deux liens utiles pour le code sont [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) et [DecisionTreeClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html).

## Résultats sur 80 profils

| Mesure | Régression logistique | Arbre de décision |
|---|---:|---:|
| Accuracy | 83,75 % | 88,75 % |
| Precision | 86,36 % | 81,25 % |
| Recall | 65,52 % | 89,66 % |
| Specificity | 94,12 % | 88,24 % |
| F1-score | 74,51 % | 85,25 % |
| VN, FP, FN, VP | 48, 3, 10, 19 | 45, 6, 3, 26 |

L’arbre retrouve 26 acheteurs contre 19. On le retient pour son rappel et son F1. La régression produit trois fausses alertes contre six. Le choix dépend donc de la conséquence des erreurs. Avec deux entrées et un seul échantillon de test utilisé pour choisir le modèle, il faudrait de nouvelles observations indépendantes pour confirmer ces résultats.

## Déployer sur Streamlit Community Cloud

Depuis [Streamlit Community Cloud](https://share.streamlit.io/), sélectionner **Create app** et l’option indiquant que l’application existe déjà. Utiliser le dépôt privé `MOUSTAID-Youssef/SmartPurchase`, la branche `main`, le fichier `app.py` et Python 3.12. Il n’y a aucun secret à ajouter. Vérifier que Streamlit a accès au dépôt choisi. Le dépôt n’a pas besoin de devenir public. Vérifier les droits de consultation avant une présentation depuis un autre compte.

Après le lancement, refaire les essais 97 et 209, puis ouvrir les quatre onglets. [Instructions officielles de déploiement](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

## Contrôles techniques facultatifs

GitHub Actions utilise les versions de requirements.txt et ajoute uniquement pour la vérification nbclient et ipykernel. Sur une installation de test, lancer les commandes suivantes depuis la racine avec le même interpréteur Python 3.12. Elles réécrivent les sorties du notebook et les fichiers de résultats.

```text
python -m pip install -r requirements.txt nbclient ipykernel
python train_model.py
python tests/verifier.py
```

Ces contrôles comparent les sorties du notebook et du script, les matrices et les cinq indicateurs calculés à la main pour chaque modèle. AppTest vérifie les deux résultats pour cinq profils du test et la fonction de prédiction rejette quatre entrées hors limites. Le dossier tests ne participe pas à la prédiction.
