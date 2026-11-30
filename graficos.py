"""Gráfico do resultado final em todos os folds, a partir das probabilidades salvas em reports/predictions/.

Não treina nada: lê o arquivo gravado pela etapa final do modelo (ver `src/predicoes.py`).

Uso no notebook:
    from src.graficos import plot_teste_folds
    fig = plot_teste_folds("xgboost", "E3_final_4folds", "XGBoost final (E3): teste nos 4 folds")
"""
from __future__ import annotations

import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve

from . import predicoes
from .metrics import ks_score


def plot_teste_folds(modelo: str, etapa: str, titulo: str | None = None, conjunto: str = "teste"):
    """Dois painéis: KS por fold (barra = média das sementes, traço = desvio entre sementes) e
    curvas ROC de cada fold (probabilidade média das sementes)."""
    df = predicoes.carregar(modelo, etapa)
    d = df[df["conjunto"] == conjunto]
    ks = (d.groupby(["fold", "semente"])
            .apply(lambda g: ks_score(g["y"].to_numpy(), g["p"].to_numpy()), include_groups=False)
            .unstack())
    media, dp = ks.mean(axis=1), ks.std(axis=1).fillna(0)

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    ax = axs[0]
    x = [str(f) for f in media.index]
    ax.bar(x, media.values, yerr=dp.values, capsize=4, color="tab:blue")
    for xi, v, e in zip(x, media.values, dp.values):
        ax.annotate(f"{v:.3f}", (xi, v + e), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=9)
    ax.axhline(media.mean(), ls="--", lw=1, color="black", label=f"média dos folds: {media.mean():.3f} ± {media.std():.3f}")
    ax.set(xlabel="fold", ylabel=f"KS de {conjunto}", ylim=(0.45, 0.62), title=f"KS de {conjunto} por fold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)

    ax = axs[1]
    m = predicoes.media_sementes(df)
    m = m[m["conjunto"] == conjunto]
    for f, g in m.groupby("fold"):
        fpr, tpr, _ = roc_curve(g["y"], g["p"])
        ax.plot(fpr, tpr, lw=1.5, label=f"fold {f} (AUROC {roc_auc_score(g['y'], g['p']):.3f})")
    ax.plot([0, 1], [0, 1], ls=":", color="gray")
    ax.set(xlabel="taxa de falsos positivos", ylabel="taxa de verdadeiros positivos",
           title=f"ROC de {conjunto} por fold (média das sementes)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    fig.suptitle(titulo or f"{modelo}: resultado final em todos os folds")
    return fig
