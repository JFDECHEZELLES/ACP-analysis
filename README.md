# ◈ ACP — Analyse en Composantes Principales

Application web interactive d'Analyse en Composantes Principales (PCA), inspirée de SIMCA-P® et XLSTAT®.

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red)
![License](https://img.shields.io/badge/License-MIT-green)

## Fonctionnalités

- **Scree Plot** — Éboulis des valeurs propres avec critère de Kaiser
- **Score Plot** — Projection des observations avec ellipses de confiance 95%
- **Cercle des corrélations** — Visualisation des loadings
- **Biplot** — Superposition scores + loadings
- **Contributions** — Barres de contribution (observations & variables)
- **Cos²** — Heatmap de qualité de représentation
- **Diagnostic** — T² Hotelling vs DModX (détection d'outliers)
- **Export Excel** — Rapport complet multi-feuilles

## Installation locale

```bash
git clone https://github.com/VOTRE_USER/acp-streamlit.git
cd acp-streamlit
pip install -r requirements.txt
streamlit run app.py
```

## Déploiement sur Streamlit Cloud

1. Poussez le repo sur GitHub
2. Allez sur [share.streamlit.io](https://share.streamlit.io)
3. Connectez votre compte GitHub
4. Sélectionnez le repo, branche `main`, fichier `app.py`
5. Cliquez **Deploy**

## Format des données

- **CSV / TSV / Excel** (.csv, .tsv, .txt, .xlsx)
- Première ligne = en-têtes des colonnes
- Colonnes numériques = variables analysées
- Colonnes texte = étiquettes / groupement (auto-détecté)
- Séparateur auto-détecté (virgule, point-virgule, tabulation)

### Exemple

```
Observation;Groupe;pH;Temperature;Pression;Densite
E1;A;7.2;25.1;101.3;1.02
E2;B;5.1;30.2;98.5;0.98
E3;C;8.1;20.5;105.2;1.06
```

## Stack technique

- **scikit-learn** — Calcul ACP
- **Plotly** — Graphiques interactifs
- **Pandas** — Manipulation des données
- **SciPy** — Ellipses de confiance
- **OpenPyXL** — Export Excel
