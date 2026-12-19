"""Interface de démonstration. Démarrer avec streamlit run app.py."""
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
from train_model import df, X_train, arbre, comparaison, mat_log, mat_arbre, predire

st.set_page_config(page_title="SmartPurchase", page_icon="🛍️", layout="centered")
st.caption("EST CASABLANCA  /  BACHELOR DAIA  /  MACHINE LEARNING")
st.title("SmartPurchase")
st.write("Un client va-t-il acheter ? Comparez les estimations de deux modèles.")
simulation, bilan, donnees, regles = st.tabs(["Prédiction", "Résultats", "Données", "Arbre"])


def pourcentage(valeur):
    return f"{valeur:.2%}".replace(".", ",").replace("%", " %")


with simulation:
    age_min, age_max = int(X_train.Age.min()), int(X_train.Age.max())
    sal_min, sal_max = int(X_train.EstimatedSalary.min()), int(X_train.EstimatedSalary.max())
    st.subheader("Profil du client")
    st.caption("Les bornes viennent des 320 profils d’entraînement. Hypothèse de démonstration : salaire annuel en USD (devise et période inconnues).")
    with st.form("profil"):
        gauche, droite = st.columns(2)
        age = gauche.number_input("Âge en années", age_min, age_max, 28, 1,
                                  help=f"De {age_min} à {age_max} ans")
        salaire = droite.number_input("Salaire annuel estimé (USD)", sal_min, sal_max, 123000, 1000)
        st.caption(f"Plages admises · {age_min} à {age_max} ans · {sal_min:,} à {sal_max:,} \\$ / an".replace(",", " "))
        lancer = st.form_submit_button("Comparer les prédictions", type="primary", width="stretch")
    if lancer:
        try:
            resultats = predire(age, salaire)
        except ValueError as erreur:
            st.error(str(erreur))
        else:
            st.caption(f"Dernier calcul · {age} ans · {salaire:,} \\$ / an".replace(",", " "))
            for zone, (nom, (classe, proba)) in zip(st.columns(2), resultats.items()):
                with zone:
                    st.markdown(f"**{nom}**")
                    st.subheader("Achat probable" if classe else "Non-achat probable")
                    st.metric("Probabilité d’achat", pourcentage(proba))
                    st.progress(proba)
            st.info("Même à 100 %, une estimation peut être fausse. Dans l’arbre, ce chiffre décrit les profils d’entraînement de la feuille.")
    else:
        st.caption("Autres exemples du test · 35 ans et 20 000 \\$, ou 46 ans et 22 000 \\$.")

with bilan:
    st.subheader("80 profils de test")
    st.write("29 achats et 51 non-achats. La classe positive est l’achat.")
    st.table(comparaison.map(pourcentage))
    st.write("L’arbre repère 7 acheteurs de plus. Il déclenche aussi 3 fausses alertes de plus.")
    st.subheader("Matrices de confusion")
    st.caption("Lignes = réalité. Colonnes = prédiction. La diagonale compte les bonnes réponses.")
    for zone, nom, matrice in zip(st.columns(2), comparaison.columns, [mat_log, mat_arbre]):
        with zone:
            st.markdown(f"**{nom}**")
            st.table({"Prédit non": {"Réel non": matrice[0, 0], "Réel oui": matrice[1, 0]},
                      "Prédit oui": {"Réel non": matrice[0, 1], "Réel oui": matrice[1, 1]}})
            st.caption(f"{matrice.trace()} bonnes réponses · {matrice[0, 1]} fausses alertes · {matrice[1, 0]} achats manqués")
    st.caption("Nous privilégions le rappel et retenons l’arbre pour cet exercice. Un seul test ne suffit pas à garantir ses performances futures.")

with donnees:
    st.subheader("Social Network Ads")
    st.write("400 profils, dont 143 achats. Chaque ligne associe un âge et un salaire estimé à une décision connue.")
    st.table(df[["Age", "EstimatedSalary", "Purchased"]].head().rename(columns={"EstimatedSalary": "Salaire annuel (USD)"}))
    st.write("Purchased vaut 1 en cas d’achat et 0 sinon. L’identifiant et le genre ne servent pas à prédire.")
    st.write("Les 400 identifiants sont différents. Aucune valeur ne manque. Le caractère réel ou simulé des profils et la devise et la période du salaire ne sont pas documentés.")
    st.markdown("[Consulter le fichier public sur GitHub](https://github.com/dsrscientist/dataset1/blob/master/Social_Network_Ads.csv)")

with regles:
    st.subheader("Trois questions au maximum")
    st.write("Commencez en haut. Allez à gauche si la condition est vraie, à droite sinon.")
    fig, ax = plt.subplots(figsize=(16, 7))
    plot_tree(arbre, feature_names=["Âge", "Salaire (USD)"], class_names=["Non", "Oui"],
              impurity=False, filled=True, rounded=True, fontsize=11, ax=ax)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("samples = effectif. value = [non-achats, achats]. class = réponse majoritaire.")
    st.write("À 28 ans et 123 000 \\$, suivez les conditions âge ≤ 44,5, salaire > 89 500 \\$ et âge > 26,5. La feuille contient 36 achats sur 41 profils.")
