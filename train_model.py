"""Entraîner les deux modèles de SmartPurchase et mesurer leurs performances."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

# Le chemin fonctionne même si la commande est lancée depuis un autre dossier.
DOSSIER = Path(__file__).resolve().parent
df = pd.read_csv(DOSSIER / "data" / "Social_Network_Ads.csv")
colonnes = ["Age", "EstimatedSalary"]
X = df[colonnes]
y = df["Purchased"]

# Le test reste à part pendant tout l'apprentissage.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# La régression utilise les deux variables à la même échelle.
scaler = StandardScaler()
X_train_std = scaler.fit_transform(X_train)
X_test_std = scaler.transform(X_test)
logistique = LogisticRegression()
logistique.fit(X_train_std, y_train)
pred_log = logistique.predict(X_test_std)

# L'arbre compare directement les valeurs à des seuils.
arbre = DecisionTreeClassifier(max_depth=3, random_state=42)
arbre.fit(X_train, y_train)
pred_arbre = arbre.predict(X_test)


def evaluer(predictions):
    """La classe positive est toujours l'achat (1)."""
    matrice = confusion_matrix(y_test, predictions, labels=[0, 1])
    vn, fp, fn, vp = matrice.ravel()
    scores = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions),
        "Recall": recall_score(y_test, predictions),
        "Specificity": vn / (vn + fp),
        "F1-score": f1_score(y_test, predictions),
    }
    return matrice, scores


mat_log, scores_log = evaluer(pred_log)
mat_arbre, scores_arbre = evaluer(pred_arbre)
comparaison = pd.DataFrame({
    "Régression logistique": scores_log,
    "Arbre de décision": scores_arbre,
})


def predire(age, salaire):
    """Renvoie la classe et la probabilité d'achat des deux modèles."""
    if not X_train.Age.min() <= age <= X_train.Age.max():
        raise ValueError("Âge hors de la plage d’entraînement.")
    if not X_train.EstimatedSalary.min() <= salaire <= X_train.EstimatedSalary.max():
        raise ValueError("Salaire hors de la plage d’entraînement.")
    client = pd.DataFrame([[age, salaire]], columns=colonnes)
    client_std = scaler.transform(client)
    return {
        "Régression logistique": (int(logistique.predict(client_std)[0]),
                                  float(logistique.predict_proba(client_std)[0, 1])),
        "Arbre de décision": (int(arbre.predict(client)[0]),
                              float(arbre.predict_proba(client)[0, 1])),
    }


if __name__ == "__main__":
    print("Effectifs train / test", len(X_train), len(X_test))
    print("Plages d'entraînement", X_train.agg(["min", "max"]))
    print("Moyennes et écarts-types", scaler.mean_, scaler.scale_)
    print("Coefficients et constante", logistique.coef_, logistique.intercept_)
    print(export_text(arbre, feature_names=colonnes, show_weights=True))
    print("Régression logistique\n", mat_log)
    print("Arbre de décision\n", mat_arbre)
    print(comparaison)
    print("Profil du fichier", predire(32, 150000))
    sortie = DOSSIER / "outputs"
    sortie.mkdir(exist_ok=True)
    comparaison.to_csv(sortie / "metriques.csv", float_format="%.10f")
    resultats = X_test.copy()
    resultats["Purchased"] = y_test
    resultats["Logistique"] = pred_log
    resultats["Arbre"] = pred_arbre
    resultats["P_logistique"] = logistique.predict_proba(X_test_std)[:, 1]
    resultats["P_arbre"] = arbre.predict_proba(X_test)[:, 1]
    resultats.to_csv(sortie / "predictions_test.csv", index_label="index_csv")
