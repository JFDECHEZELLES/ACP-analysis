import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from scipy import stats
from io import BytesIO, StringIO

# ─────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ACP — Analyse en Composantes Principales",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

PALETTE = [
    "#E63946", "#457B9D", "#2A9D8F", "#E9C46A", "#F4A261",
    "#6A4C93", "#1982C4", "#8AC926", "#FF595E", "#6D6875",
]

# ─────────────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600;700&display=swap');
    
    .stApp { font-family: 'Source Sans 3', sans-serif; }
    
    .main-header {
        background: linear-gradient(135deg, #1D3557, #457B9D);
        color: white;
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
    }
    .main-header h1 { margin: 0; font-size: 1.8rem; font-weight: 700; }
    .main-header p { margin: 0.3rem 0 0 0; opacity: 0.8; font-size: 0.9rem; }
    
    .metric-card {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        text-align: center;
    }
    .metric-card .value { font-size: 1.6rem; font-weight: 700; color: #1D3557; }
    .metric-card .label { font-size: 0.8rem; color: #64748b; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_demo_data():
    """Jeu de données de démonstration."""
    np.random.seed(42)
    data = {
        "Observation": [f"E{i+1}" for i in range(30)],
        "Groupe": (["A"] * 10 + ["B"] * 10 + ["C"] * 10),
        "pH": np.concatenate([
            np.random.normal(7.1, 0.3, 10),
            np.random.normal(5.2, 0.3, 10),
            np.random.normal(8.2, 0.3, 10),
        ]),
        "Temperature": np.concatenate([
            np.random.normal(25.5, 1.0, 10),
            np.random.normal(30.5, 1.0, 10),
            np.random.normal(20.5, 1.0, 10),
        ]),
        "Pression": np.concatenate([
            np.random.normal(101.2, 0.8, 10),
            np.random.normal(98.5, 0.8, 10),
            np.random.normal(105.5, 0.8, 10),
        ]),
        "Densite": np.concatenate([
            np.random.normal(1.02, 0.01, 10),
            np.random.normal(0.97, 0.01, 10),
            np.random.normal(1.06, 0.01, 10),
        ]),
        "Viscosite": np.concatenate([
            np.random.normal(0.88, 0.05, 10),
            np.random.normal(1.22, 0.06, 10),
            np.random.normal(0.72, 0.04, 10),
        ]),
        "Conductivite": np.concatenate([
            np.random.normal(4.5, 0.3, 10),
            np.random.normal(6.0, 0.3, 10),
            np.random.normal(3.2, 0.3, 10),
        ]),
    }
    return pd.DataFrame(data)


def detect_columns(df):
    """Détecte automatiquement les colonnes numériques, labels et groupes."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    text_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    
    label_col = text_cols[0] if text_cols else None
    group_col = text_cols[1] if len(text_cols) > 1 else None
    
    return numeric_cols, label_col, group_col


@st.cache_data
def run_pca(X, n_components, scaling="standardize"):
    """Exécute l'ACP avec scikit-learn."""
    if scaling == "standardize":
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = X - X.mean(axis=0)
    
    pca = PCA(n_components=n_components)
    scores = pca.fit_transform(X_scaled)
    
    return pca, scores, X_scaled


def confidence_ellipse(x, y, confidence=0.95):
    """Calcule l'ellipse de confiance pour un groupe de points."""
    if len(x) < 3:
        return None
    cov_matrix = np.cov(x, y)
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    order = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    
    chi2_val = stats.chi2.ppf(confidence, df=2)
    angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
    
    theta = np.linspace(0, 2 * np.pi, 100)
    a = np.sqrt(chi2_val * max(0, eigenvalues[0]))
    b = np.sqrt(chi2_val * max(0, eigenvalues[1]))
    
    ellipse_x = a * np.cos(theta)
    ellipse_y = b * np.sin(theta)
    
    R = np.array([[np.cos(np.radians(angle)), -np.sin(np.radians(angle))],
                   [np.sin(np.radians(angle)),  np.cos(np.radians(angle))]])
    ellipse = R @ np.array([ellipse_x, ellipse_y])
    
    return ellipse[0] + np.mean(x), ellipse[1] + np.mean(y)


def compute_contributions(scores, eigenvalues, n_obs):
    """Contributions des observations aux composantes (en %)."""
    contrib = np.zeros_like(scores)
    for k in range(scores.shape[1]):
        if eigenvalues[k] > 0:
            contrib[:, k] = (scores[:, k] ** 2) / (n_obs * eigenvalues[k]) * 100
    return contrib


def compute_cos2(scores):
    """Cos² des observations."""
    d2 = np.sum(scores ** 2, axis=1, keepdims=True)
    d2[d2 == 0] = 1
    return scores ** 2 / d2


def compute_hotelling_t2(scores, eigenvalues):
    """T² de Hotelling."""
    t2 = np.zeros(scores.shape[0])
    for k in range(scores.shape[1]):
        if eigenvalues[k] > 0:
            t2 += scores[:, k] ** 2 / eigenvalues[k]
    return t2


def compute_dmodx(X_scaled, scores, loadings):
    """Distance au modèle (DModX)."""
    X_hat = scores @ loadings
    residuals = X_scaled - X_hat
    return np.sqrt(np.sum(residuals ** 2, axis=1))


# ─────────────────────────────────────────────────────────────────
# Plot functions
# ─────────────────────────────────────────────────────────────────
def plot_scree(eigenvalues, explained_var, cum_var):
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    
    fig.add_trace(go.Bar(
        x=[f"PC{i+1}" for i in range(len(eigenvalues))],
        y=eigenvalues,
        name="Valeur propre",
        marker_color="#457B9D",
        opacity=0.85,
        text=[f"{v:.1f}%" for v in explained_var],
        textposition="outside",
        textfont=dict(size=10),
    ), secondary_y=False)
    
    fig.add_trace(go.Scatter(
        x=[f"PC{i+1}" for i in range(len(cum_var))],
        y=cum_var,
        name="% cumulé",
        mode="lines+markers",
        line=dict(color="#E63946", width=2.5),
        marker=dict(size=8, color="#E63946"),
    ), secondary_y=True)
    
    # Kaiser criterion
    fig.add_hline(y=1.0, line_dash="dash", line_color="#E63946",
                  opacity=0.5, annotation_text="Kaiser (λ=1)",
                  secondary_y=False)
    
    fig.update_layout(
        title="Éboulis des valeurs propres (Scree Plot)",
        template="plotly_white",
        height=420,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        font=dict(family="Source Sans 3"),
    )
    fig.update_yaxes(title_text="Valeur propre", secondary_y=False)
    fig.update_yaxes(title_text="% variance cumulée", secondary_y=True, range=[0, 105])
    
    return fig


def plot_scores(scores, pc_x, pc_y, explained_var, obs_names, groups=None,
                show_labels=True, show_ellipses=True):
    fig = go.Figure()
    
    if groups is not None:
        unique_groups = groups.unique()
        for i, g in enumerate(unique_groups):
            mask = groups == g
            color = PALETTE[i % len(PALETTE)]
            
            fig.add_trace(go.Scatter(
                x=scores[mask, pc_x],
                y=scores[mask, pc_y],
                mode="markers+text" if show_labels else "markers",
                name=str(g),
                text=obs_names[mask] if show_labels else None,
                textposition="top right",
                textfont=dict(size=8),
                marker=dict(size=9, color=color, line=dict(width=1, color="white")),
                hovertemplate="%{text}<br>PC%d: %%{x:.3f}<br>PC%d: %%{y:.3f}<extra>%s</extra>"
                % (pc_x + 1, pc_y + 1, g),
            ))
            
            if show_ellipses and mask.sum() >= 3:
                ellipse = confidence_ellipse(scores[mask, pc_x], scores[mask, pc_y])
                if ellipse is not None:
                    fig.add_trace(go.Scatter(
                        x=ellipse[0], y=ellipse[1],
                        mode="lines",
                        line=dict(color=color, dash="dash", width=1.5),
                        fill="toself",
                        fillcolor=color,
                        opacity=0.08,
                        showlegend=False,
                        hoverinfo="skip",
                    ))
    else:
        fig.add_trace(go.Scatter(
            x=scores[:, pc_x],
            y=scores[:, pc_y],
            mode="markers+text" if show_labels else "markers",
            text=obs_names if show_labels else None,
            textposition="top right",
            textfont=dict(size=8),
            marker=dict(size=9, color="#457B9D", line=dict(width=1, color="white")),
        ))
    
    fig.add_hline(y=0, line_color="#cbd5e1", line_width=0.5)
    fig.add_vline(x=0, line_color="#cbd5e1", line_width=0.5)
    
    fig.update_layout(
        title=f"Score Plot — PC{pc_x+1} vs PC{pc_y+1}",
        xaxis_title=f"PC{pc_x+1} ({explained_var[pc_x]:.1f}%)",
        yaxis_title=f"PC{pc_y+1} ({explained_var[pc_y]:.1f}%)",
        template="plotly_white",
        height=520,
        font=dict(family="Source Sans 3"),
    )
    
    return fig


def plot_loadings(loadings, pc_x, pc_y, explained_var, var_names, use_corr=True, eigenvalues=None):
    fig = go.Figure()
    
    if use_corr and eigenvalues is not None:
        coords_x = loadings[:, pc_x] * np.sqrt(eigenvalues[pc_x])
        coords_y = loadings[:, pc_y] * np.sqrt(eigenvalues[pc_y])
        # Correlation circle
        theta = np.linspace(0, 2 * np.pi, 100)
        fig.add_trace(go.Scatter(
            x=np.cos(theta), y=np.sin(theta),
            mode="lines", line=dict(color="#94a3b8", dash="dash", width=1),
            showlegend=False, hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=0.7071 * np.cos(theta), y=0.7071 * np.sin(theta),
            mode="lines", line=dict(color="#e2e8f0", dash="dot", width=0.5),
            showlegend=False, hoverinfo="skip",
        ))
    else:
        coords_x = loadings[:, pc_x]
        coords_y = loadings[:, pc_y]
    
    # Arrows
    for i, var in enumerate(var_names):
        fig.add_annotation(
            x=coords_x[i], y=coords_y[i],
            ax=0, ay=0,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True,
            arrowhead=3, arrowsize=1.2, arrowwidth=2,
            arrowcolor="#1D3557",
        )
        fig.add_trace(go.Scatter(
            x=[coords_x[i]], y=[coords_y[i]],
            mode="text",
            text=[var],
            textposition="top center",
            textfont=dict(size=11, color="#E63946", family="Source Sans 3"),
            showlegend=False,
            hovertemplate=f"{var}<br>PC{pc_x+1}: {coords_x[i]:.3f}<br>PC{pc_y+1}: {coords_y[i]:.3f}<extra></extra>",
        ))
    
    fig.add_hline(y=0, line_color="#cbd5e1", line_width=0.5)
    fig.add_vline(x=0, line_color="#cbd5e1", line_width=0.5)
    
    title = "Cercle des corrélations" if use_corr else "Loading Plot"
    fig.update_layout(
        title=f"{title} — PC{pc_x+1} vs PC{pc_y+1}",
        xaxis_title=f"PC{pc_x+1} ({explained_var[pc_x]:.1f}%)",
        yaxis_title=f"PC{pc_y+1} ({explained_var[pc_y]:.1f}%)",
        template="plotly_white",
        height=520,
        xaxis=dict(scaleanchor="y", scaleratio=1),
        font=dict(family="Source Sans 3"),
    )
    
    return fig


def plot_biplot(scores, loadings, pc_x, pc_y, explained_var, obs_names, var_names,
                groups=None, show_labels=True):
    fig = go.Figure()
    
    # Scores
    if groups is not None:
        unique_groups = groups.unique()
        for i, g in enumerate(unique_groups):
            mask = groups == g
            color = PALETTE[i % len(PALETTE)]
            fig.add_trace(go.Scatter(
                x=scores[mask, pc_x], y=scores[mask, pc_y],
                mode="markers+text" if show_labels else "markers",
                name=str(g),
                text=obs_names[mask] if show_labels else None,
                textposition="top right",
                textfont=dict(size=7, color="#64748b"),
                marker=dict(size=7, color=color, opacity=0.75, line=dict(width=0.8, color="white")),
            ))
    else:
        fig.add_trace(go.Scatter(
            x=scores[:, pc_x], y=scores[:, pc_y],
            mode="markers+text" if show_labels else "markers",
            name="Observations",
            text=obs_names if show_labels else None,
            textposition="top right",
            textfont=dict(size=7, color="#64748b"),
            marker=dict(size=7, color="#457B9D", opacity=0.75),
        ))
    
    # Scale loadings
    score_range = max(
        np.abs(scores[:, pc_x]).max(),
        np.abs(scores[:, pc_y]).max(),
    )
    loading_range = max(
        np.abs(loadings[:, pc_x]).max(),
        np.abs(loadings[:, pc_y]).max(),
    )
    scale = score_range / loading_range if loading_range > 0 else 1
    
    for i, var in enumerate(var_names):
        lx, ly = loadings[i, pc_x] * scale * 0.8, loadings[i, pc_y] * scale * 0.8
        fig.add_annotation(
            x=lx, y=ly, ax=0, ay=0,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=3, arrowsize=1.2, arrowwidth=2,
            arrowcolor="#E63946",
        )
        fig.add_trace(go.Scatter(
            x=[lx], y=[ly], mode="text", text=[var],
            textposition="top center",
            textfont=dict(size=10, color="#E63946", family="Source Sans 3"),
            showlegend=False,
        ))
    
    fig.add_hline(y=0, line_color="#e2e8f0", line_width=0.5)
    fig.add_vline(x=0, line_color="#e2e8f0", line_width=0.5)
    
    fig.update_layout(
        title=f"Biplot — PC{pc_x+1} vs PC{pc_y+1}",
        xaxis_title=f"PC{pc_x+1} ({explained_var[pc_x]:.1f}%)",
        yaxis_title=f"PC{pc_y+1} ({explained_var[pc_y]:.1f}%)",
        template="plotly_white",
        height=520,
        font=dict(family="Source Sans 3"),
    )
    return fig


def plot_contributions(values, labels, pc, type_label="observations"):
    threshold = 100.0 / len(values)
    colors = ["#457B9D" if v >= threshold else "#94a3b8" for v in values]
    
    fig = go.Figure(go.Bar(
        x=labels, y=values,
        marker_color=colors,
        opacity=0.85,
        hovertemplate="%{x}: %{y:.2f}%<extra></extra>",
    ))
    
    fig.add_hline(y=threshold, line_dash="dash", line_color="#E63946", opacity=0.6,
                  annotation_text=f"Seuil ({threshold:.1f}%)")
    
    fig.update_layout(
        title=f"Contributions des {type_label} — PC{pc+1}",
        yaxis_title="Contribution (%)",
        template="plotly_white",
        height=400,
        font=dict(family="Source Sans 3"),
    )
    return fig


def plot_cos2_heatmap(cos2, labels, n_comp=5):
    n_comp = min(n_comp, cos2.shape[1])
    
    fig = go.Figure(go.Heatmap(
        z=cos2[:, :n_comp],
        x=[f"PC{i+1}" for i in range(n_comp)],
        y=labels,
        colorscale="YlOrRd",
        text=np.round(cos2[:, :n_comp], 3),
        texttemplate="%{text:.3f}",
        textfont=dict(size=10),
        hovertemplate="%{y} × %{x}: %{z:.4f}<extra></extra>",
    ))
    
    fig.update_layout(
        title="Qualité de représentation (cos²)",
        template="plotly_white",
        height=max(300, len(labels) * 30 + 100),
        font=dict(family="Source Sans 3"),
    )
    return fig


def plot_diagnostic(t2, dmodx, obs_names, n_comp):
    t2_thresh = n_comp * 2
    dmodx_mean = np.mean(dmodx)
    dmodx_std = np.std(dmodx)
    d_thresh = dmodx_mean + 2 * dmodx_std
    
    outliers = (t2 > t2_thresh) | (dmodx > d_thresh)
    colors = ["#E63946" if o else "#457B9D" for o in outliers]
    sizes = [10 if o else 7 for o in outliers]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=t2, y=dmodx,
        mode="markers+text",
        text=[n if o else "" for n, o in zip(obs_names, outliers)],
        textposition="top right",
        textfont=dict(size=9, color="#E63946"),
        marker=dict(size=sizes, color=colors, line=dict(width=1, color="white")),
        hovertemplate="%{text}<br>T²: %{x:.3f}<br>DModX: %{y:.3f}<extra></extra>",
    ))
    
    fig.add_vline(x=t2_thresh, line_dash="dash", line_color="#E63946", opacity=0.4,
                  annotation_text="Seuil T²")
    fig.add_hline(y=d_thresh, line_dash="dash", line_color="#E63946", opacity=0.4,
                  annotation_text="Seuil DModX")
    
    fig.update_layout(
        title="Diagnostic — T² Hotelling vs DModX",
        xaxis_title="T² Hotelling",
        yaxis_title="DModX (distance résiduelle)",
        template="plotly_white",
        height=450,
        font=dict(family="Source Sans 3"),
    )
    return fig


# ─────────────────────────────────────────────────────────────────
# Excel export
# ─────────────────────────────────────────────────────────────────
def export_to_excel(pca_model, scores, contributions, cos2, t2, dmodx,
                    obs_names, var_names, groups):
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        # Eigenvalues
        eig_df = pd.DataFrame({
            "Composante": [f"PC{i+1}" for i in range(len(pca_model.explained_variance_))],
            "Valeur propre": pca_model.explained_variance_,
            "% Variance": pca_model.explained_variance_ratio_ * 100,
            "% Cumulé": np.cumsum(pca_model.explained_variance_ratio_) * 100,
        })
        eig_df.to_excel(writer, sheet_name="Valeurs propres", index=False)
        
        # Scores
        scores_df = pd.DataFrame(
            scores,
            columns=[f"PC{i+1}" for i in range(scores.shape[1])],
            index=obs_names,
        )
        if groups is not None:
            scores_df.insert(0, "Groupe", groups.values)
        scores_df.to_excel(writer, sheet_name="Scores")
        
        # Loadings
        loadings_df = pd.DataFrame(
            pca_model.components_.T,
            columns=[f"PC{i+1}" for i in range(pca_model.n_components_)],
            index=var_names,
        )
        loadings_df.to_excel(writer, sheet_name="Loadings")
        
        # Contributions
        contrib_df = pd.DataFrame(
            contributions,
            columns=[f"PC{i+1}" for i in range(contributions.shape[1])],
            index=obs_names,
        )
        contrib_df.to_excel(writer, sheet_name="Contributions")
        
        # Cos2
        cos2_df = pd.DataFrame(
            cos2,
            columns=[f"PC{i+1}" for i in range(cos2.shape[1])],
            index=obs_names,
        )
        cos2_df.to_excel(writer, sheet_name="Cos2")
        
        # Diagnostics
        diag_df = pd.DataFrame({
            "Observation": obs_names,
            "T2_Hotelling": t2,
            "DModX": dmodx,
        })
        diag_df.to_excel(writer, sheet_name="Diagnostic", index=False)
    
    return output.getvalue()


# ─────────────────────────────────────────────────────────────────
# Main App
# ─────────────────────────────────────────────────────────────────
def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>◈ Analyse en Composantes Principales</h1>
        <p>Exploration multivariée interactive — inspirée de SIMCA-P® & XLSTAT®</p>
    </div>
    """, unsafe_allow_html=True)
    
    # ── Sidebar ──────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### 📂 Données")
        
        data_source = st.radio(
            "Source de données",
            ["Données démo", "Importer CSV/Excel"],
            label_visibility="collapsed",
        )
        
        df = None
        
        if data_source == "Données démo":
            df = load_demo_data()
            st.success("Jeu de données démo chargé (30 obs × 6 var)")
        else:
            uploaded = st.file_uploader(
                "Importer un fichier",
                type=["csv", "tsv", "txt", "xlsx", "xls"],
            )
            if uploaded:
                try:
                    if uploaded.name.endswith((".xlsx", ".xls")):
                        df = pd.read_excel(uploaded)
                    else:
                        content = uploaded.read().decode("utf-8")
                        # Auto-detect separator
                        first_line = content.split("\n")[0]
                        if "\t" in first_line:
                            sep = "\t"
                        elif ";" in first_line:
                            sep = ";"
                        else:
                            sep = ","
                        df = pd.read_csv(StringIO(content), sep=sep)
                    st.success(f"✓ {df.shape[0]} observations × {df.shape[1]} colonnes")
                except Exception as e:
                    st.error(f"Erreur de lecture: {e}")
        
        if df is None:
            st.info("Chargez des données pour commencer l'analyse.")
            st.stop()
        
        st.markdown("---")
        
        # Column detection
        numeric_cols, label_col, group_col = detect_columns(df)
        
        if len(numeric_cols) < 2:
            st.error("Il faut au moins 2 variables numériques.")
            st.stop()
        
        st.markdown("### ⚙️ Paramètres")
        
        # Variable selection
        selected_vars = st.multiselect(
            "Variables actives",
            numeric_cols,
            default=numeric_cols,
        )
        
        if len(selected_vars) < 2:
            st.warning("Sélectionnez au moins 2 variables.")
            st.stop()
        
        # Labels
        text_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        label_option = st.selectbox(
            "Étiquettes des observations",
            ["Index"] + text_cols,
        )
        
        # Group
        group_option = st.selectbox(
            "Variable de groupement",
            ["Aucun"] + text_cols,
        )
        
        # Scaling
        scaling = st.selectbox(
            "Prétraitement",
            ["standardize", "center"],
            format_func=lambda x: "Centré-réduit (corrélation)" if x == "standardize" else "Centré (covariance)",
        )
        
        # Number of components
        max_comp = min(len(selected_vars), df.shape[0] - 1)
        n_components = st.slider(
            "Nombre de composantes",
            min_value=2,
            max_value=max_comp,
            value=min(max_comp, len(selected_vars)),
        )
        
        st.markdown("---")
        st.markdown("### 🎨 Affichage")
        show_labels = st.checkbox("Étiquettes", value=True)
        show_ellipses = st.checkbox("Ellipses de confiance 95%", value=True)
        use_corr_circle = st.checkbox("Cercle des corrélations", value=True)
    
    # ── Prepare data ─────────────────────────────────────────────
    X = df[selected_vars].values
    
    if label_option == "Index":
        obs_names = np.array([f"Obs {i+1}" for i in range(len(df))])
    else:
        obs_names = df[label_option].astype(str).values
    
    groups = df[group_option] if group_option != "Aucun" else None
    var_names = selected_vars
    
    # Check for NaN
    nan_mask = np.isnan(X).any(axis=1)
    if nan_mask.any():
        st.warning(f"⚠️ {nan_mask.sum()} observations avec valeurs manquantes supprimées.")
        X = X[~nan_mask]
        obs_names = obs_names[~nan_mask]
        if groups is not None:
            groups = groups[~nan_mask].reset_index(drop=True)
    
    if X.shape[0] < 3:
        st.error("Il faut au moins 3 observations valides.")
        st.stop()
    
    # ── Run PCA ──────────────────────────────────────────────────
    pca_model, scores, X_scaled = run_pca(X, n_components, scaling)
    
    eigenvalues = pca_model.explained_variance_
    explained_var = pca_model.explained_variance_ratio_ * 100
    cum_var = np.cumsum(explained_var)
    loadings = pca_model.components_.T  # (p, k)
    
    contributions = compute_contributions(scores, eigenvalues, X.shape[0])
    cos2_obs = compute_cos2(scores)
    t2 = compute_hotelling_t2(scores, eigenvalues)
    dmodx = compute_dmodx(X_scaled, scores, pca_model.components_)
    
    # Loading cos2 (quality of representation for variables)
    var_cos2 = loadings ** 2
    
    # ── Metrics ──────────────────────────────────────────────────
    kaiser_count = int(np.sum(eigenvalues >= 1))
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""<div class="metric-card">
            <div class="value">{X.shape[0]}</div>
            <div class="label">Observations</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class="metric-card">
            <div class="value">{len(var_names)}</div>
            <div class="label">Variables</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""<div class="metric-card">
            <div class="value">{kaiser_count}</div>
            <div class="label">Comp. Kaiser</div>
        </div>""", unsafe_allow_html=True)
    with col4:
        st.markdown(f"""<div class="metric-card">
            <div class="value">{cum_var[1]:.1f}%</div>
            <div class="label">Var. PC1+PC2</div>
        </div>""", unsafe_allow_html=True)
    
    st.markdown("")
    
    # ── Tabs ─────────────────────────────────────────────────────
    tabs = st.tabs([
        "📊 Éboulis",
        "⚬ Scores",
        "🎯 Loadings",
        "◈ Biplot",
        "▥ Contributions",
        "◧ Cos²",
        "⚠ Diagnostic",
        "▤ Tableaux",
        "💾 Export",
    ])
    
    # Component selectors
    pc_cols = st.columns([1, 1, 6])
    with pc_cols[0]:
        pc_x = st.selectbox("Axe X", list(range(n_components)),
                            format_func=lambda x: f"PC{x+1}", key="pcx")
    with pc_cols[1]:
        pc_y = st.selectbox("Axe Y", list(range(n_components)),
                            format_func=lambda x: f"PC{x+1}", index=min(1, n_components-1), key="pcy")
    
    # ── Tab: Scree ───────────────────────────────────────────────
    with tabs[0]:
        st.plotly_chart(plot_scree(eigenvalues, explained_var, cum_var), use_container_width=True)
        
        eig_df = pd.DataFrame({
            "Composante": [f"PC{i+1}" for i in range(len(eigenvalues))],
            "Valeur propre": np.round(eigenvalues, 4),
            "% Variance": np.round(explained_var, 2),
            "% Cumulé": np.round(cum_var, 2),
        })
        st.dataframe(eig_df, use_container_width=True, hide_index=True)
    
    # ── Tab: Scores ──────────────────────────────────────────────
    with tabs[1]:
        st.plotly_chart(
            plot_scores(scores, pc_x, pc_y, explained_var, obs_names,
                       groups=groups, show_labels=show_labels, show_ellipses=show_ellipses),
            use_container_width=True,
        )
    
    # ── Tab: Loadings ────────────────────────────────────────────
    with tabs[2]:
        st.plotly_chart(
            plot_loadings(loadings, pc_x, pc_y, explained_var, var_names,
                         use_corr=use_corr_circle, eigenvalues=eigenvalues),
            use_container_width=True,
        )
    
    # ── Tab: Biplot ──────────────────────────────────────────────
    with tabs[3]:
        st.plotly_chart(
            plot_biplot(scores, loadings, pc_x, pc_y, explained_var,
                       obs_names, var_names, groups=groups, show_labels=show_labels),
            use_container_width=True,
        )
    
    # ── Tab: Contributions ───────────────────────────────────────
    with tabs[4]:
        contrib_col1, contrib_col2 = st.columns(2)
        with contrib_col1:
            contrib_type = st.radio("Type", ["Observations", "Variables"], horizontal=True, key="ctype")
        with contrib_col2:
            contrib_pc = st.selectbox("Composante", list(range(n_components)),
                                      format_func=lambda x: f"PC{x+1}", key="cpc")
        
        if contrib_type == "Observations":
            fig_c = plot_contributions(contributions[:, contrib_pc], obs_names, contrib_pc, "observations")
        else:
            # Variable contributions
            var_contrib = (loadings[:, contrib_pc] ** 2) / np.sum(loadings[:, contrib_pc] ** 2) * 100
            fig_c = plot_contributions(var_contrib, var_names, contrib_pc, "variables")
        
        st.plotly_chart(fig_c, use_container_width=True)
    
    # ── Tab: Cos² ────────────────────────────────────────────────
    with tabs[5]:
        cos2_choice = st.radio("Afficher", ["Variables", "Observations"], horizontal=True, key="cos2c")
        
        if cos2_choice == "Variables":
            st.plotly_chart(
                plot_cos2_heatmap(var_cos2, var_names, n_comp=n_components),
                use_container_width=True,
            )
        else:
            st.plotly_chart(
                plot_cos2_heatmap(cos2_obs, obs_names, n_comp=min(5, n_components)),
                use_container_width=True,
            )
    
    # ── Tab: Diagnostic ──────────────────────────────────────────
    with tabs[6]:
        st.plotly_chart(
            plot_diagnostic(t2, dmodx, obs_names, n_components),
            use_container_width=True,
        )
        
        # Outlier summary
        t2_thresh = n_components * 2
        d_thresh = np.mean(dmodx) + 2 * np.std(dmodx)
        outlier_mask = (t2 > t2_thresh) | (dmodx > d_thresh)
        
        if outlier_mask.any():
            st.warning(f"⚠️ {outlier_mask.sum()} outlier(s) potentiel(s) détecté(s)")
            out_df = pd.DataFrame({
                "Observation": obs_names[outlier_mask],
                "T² Hotelling": np.round(t2[outlier_mask], 3),
                "DModX": np.round(dmodx[outlier_mask], 3),
            })
            st.dataframe(out_df, use_container_width=True, hide_index=True)
        else:
            st.success("✓ Aucun outlier majeur détecté")
    
    # ── Tab: Tables ──────────────────────────────────────────────
    with tabs[7]:
        table_choice = st.selectbox("Tableau", [
            "Scores", "Loadings", "Contributions (obs)",
            "Cos² (obs)", "Cos² (var)", "Matrice de corrélation",
        ])
        
        if table_choice == "Scores":
            df_t = pd.DataFrame(scores, columns=[f"PC{i+1}" for i in range(n_components)], index=obs_names)
            if groups is not None:
                df_t.insert(0, "Groupe", groups.values)
            st.dataframe(df_t.round(4), use_container_width=True)
        
        elif table_choice == "Loadings":
            df_t = pd.DataFrame(loadings, columns=[f"PC{i+1}" for i in range(n_components)], index=var_names)
            st.dataframe(df_t.round(4), use_container_width=True)
        
        elif table_choice == "Contributions (obs)":
            df_t = pd.DataFrame(contributions, columns=[f"PC{i+1}" for i in range(n_components)], index=obs_names)
            st.dataframe(df_t.round(3).style.background_gradient(cmap="YlOrRd", axis=0), use_container_width=True)
        
        elif table_choice == "Cos² (obs)":
            df_t = pd.DataFrame(cos2_obs, columns=[f"PC{i+1}" for i in range(n_components)], index=obs_names)
            st.dataframe(df_t.round(4).style.background_gradient(cmap="YlOrRd", axis=0), use_container_width=True)
        
        elif table_choice == "Cos² (var)":
            df_t = pd.DataFrame(var_cos2, columns=[f"PC{i+1}" for i in range(n_components)], index=var_names)
            st.dataframe(df_t.round(4).style.background_gradient(cmap="YlOrRd", axis=0), use_container_width=True)
        
        elif table_choice == "Matrice de corrélation":
            corr = np.corrcoef(X.T)
            df_t = pd.DataFrame(corr, columns=var_names, index=var_names)
            st.dataframe(df_t.round(4).style.background_gradient(cmap="RdBu_r", vmin=-1, vmax=1), use_container_width=True)
    
    # ── Tab: Export ──────────────────────────────────────────────
    with tabs[8]:
        st.markdown("### 💾 Exporter les résultats")
        
        xlsx_data = export_to_excel(pca_model, scores, contributions, cos2_obs, t2, dmodx,
                                     obs_names, var_names, groups)
        
        st.download_button(
            label="📥 Télécharger le rapport Excel complet",
            data=xlsx_data,
            file_name="acp_resultats.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
        
        st.info("Le fichier Excel contient 6 feuilles : Valeurs propres, Scores, Loadings, Contributions, Cos², Diagnostic.")


if __name__ == "__main__":
    main()
