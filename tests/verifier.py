"""Contrôles de reproductibilité du projet. Lancer depuis la racine."""
from pathlib import Path
import sys
import math
import nbformat
from streamlit.testing.v1 import AppTest
import pandas as pd

racine = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(racine))
import train_model as t

assert t.df.shape == (400, 5) and not t.df.isna().any().any()
assert t.df["User ID"].nunique() == 400
assert t.df.duplicated(t.colonnes + ["Purchased"]).sum() == 33
assert t.X_train.index.intersection(t.X_test.index).empty
assert len(t.X_train) == 320 and len(t.X_test) == 80
assert t.y_test.value_counts().to_dict() == {0: 51, 1: 29}
assert t.arbre.get_depth() == 3
assert (t.scaler.mean_ == t.X_train.mean().values).all()
for mat, scores, attendu in [(t.mat_log, t.scores_log, [48, 3, 10, 19]),
                              (t.mat_arbre, t.scores_arbre, [45, 6, 3, 26])]:
    vn, fp, fn, vp = attendu
    assert mat.ravel().tolist() == attendu
    formules = [(vn+vp)/80, vp/(vp+fp), vp/(vp+fn), vn/(vn+fp), 2*vp/(2*vp+fp+fn)]
    for valeur, calcul in zip(scores.values(), formules):
        assert math.isclose(valeur, calcul)

cibles = ["metriques.csv", "predictions_test.csv"]
reference = [pd.read_csv(racine / "outputs" / nom) for nom in cibles]
chemin = racine / "notebooks" / "SmartPurchase.ipynb"
nb = nbformat.read(chemin, as_version=4)
nbformat.validate(nb)
# Le notebook principal est conçu pour Colab et télécharge les données via Kaggle.
# En CI, vérifier sa structure sans dépendre d'un téléchargement externe.
cellules_code = ["".join(c.source) if isinstance(c.source, list) else c.source
                 for c in nb.cells if c.cell_type == "code"]
code = "\\n".join(cellules_code)
etapes = ["X_train, X_test, y_train, y_test = train_test_split(",
          "scaler = StandardScaler()", "logistique.fit(", "arbre.fit(",
          "mat_log, scores_log = evaluer("]
positions = [code.index(etape) for etape in etapes]
assert positions == sorted(positions), "Ordre des étapes incorrect dans le notebook"
assert "scaler.fit_transform(X_train)" in code
assert "scaler.transform(X_test)" in code
assert "Copy_of_My_SmartPurchase.ipynb" not in str(chemin)
print("OK notebook validé : ordre entraînement/test, standardisation et modèles.")

app = AppTest.from_file(str(racine / "app.py"), default_timeout=45).run()
assert not app.exception, app.exception
for idx in [1, 97, 209, 16, 378]:
    age, salaire = map(int, t.X_test.loc[idx])
    resultats = t.predire(age, salaire)
    print("Cas du test", idx, age, salaire, int(t.y_test[idx]), resultats)
    app.number_input[0].set_value(age)
    app.number_input[1].set_value(salaire)
    app.button[0].click().run()
    assert not app.exception and not app.error, app.exception
    assert len(app.metric) == 2
    for k, (classe, proba) in enumerate(resultats.values()):
        assert app.metric[k].value == f"{proba:.2%}".replace(".", ",").replace("%", " %")
        assert app.subheader[k+1].value == ("Achat probable" if classe else "Non-achat probable")
        assert classe == int(reference[1].set_index("index_csv").loc[idx, ["Logistique","Arbre"][k]])
for profil in [(17, 20000), (61, 20000), (30, 14999), (30, 150001)]:
    try:
        t.predire(*profil)
        raise AssertionError(profil)
    except ValueError:
        pass
print("OK Streamlit, 5 profils du test, 2 modèles, 4 refus hors limites.")
