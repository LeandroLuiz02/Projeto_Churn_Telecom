"""Predições salvas por modelo + análises que dependem delas (KS fora da amostra, ensembles).

Por que existe: os CSVs de `reports/tables/` guardam só as MÉTRICAS. Sem as probabilidades não dá
para (a) calcular o KS "fora da amostra" com todos os 7.043 clientes, (b) ter intervalo de confiança
por bootstrap, (c) comparar dois modelos de forma pareada e (d) testar ensembles entre famílias
(MLP + XGBoost + TabPFN...) sem retreinar nada.

Formato (`reports/predictions/<modelo>_<etapa>.csv.gz`, uma linha por cliente ORIGINAL):
    modelo, etapa, variante, fold, semente, conjunto, id_origem, y, p
- só `validacao` e `teste` (sem linhas repetidas pelo oversampling); `p` = probabilidade de churn.
- os testes dos 4 folds particionam o dataset: juntando `conjunto == "teste"` de todos os folds,
  cada cliente aparece UMA vez por semente (previsão fora da amostra).

Regras de uso (as mesmas do projeto): escolher hiperparâmetros/etapas só com a VALIDAÇÃO; o teste serve
para registrar e comparar o resultado final.

Exemplo (notebook de análise):
    from src import predicoes as pr
    xgb = pr.media_sementes(pr.carregar("xgboost", "E3_final_4folds"))
    mlp = pr.media_sementes(pr.carregar("mlp", "E4_final_4folds"))
    pr.resumo({"xgboost": xgb, "mlp": mlp, "ensemble": pr.ensemble({"xgboost": xgb, "mlp": mlp})})
    pr.comparar(xgb, mlp)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config as cfg
from .metrics import evaluate_sets, ks_score, save_results
from .split_data import load_ids

PRED_COLS = ["modelo", "etapa", "variante", "fold", "semente", "conjunto", "id_origem", "y", "p"]
_CHAVE = ["variante", "fold", "semente"]


def _arquivo(modelo: str, etapa: str, out_dir: Path) -> Path:
    return Path(out_dir) / f"{modelo}_{etapa}.csv.gz"


# Salvar / carregar
def salvar_predicoes(modelo: str, etapa: str, variante: str, fold: int, saidas: dict,
                     out_dir: Path = cfg.REPORTS_PREDICTIONS) -> Path:
    """Grava as probabilidades de validação e teste de cada semente de UM fold.

    `saidas[semente]["scores"] = {conjunto: (y, p)}` é o que `avaliar_configuracao` já devolve.
    As linhas seguem a ordem de `ids_origem.csv`; repetidas (oversampling) são descartadas.
    Regravar o mesmo (variante, fold, semente) substitui as linhas antigas.
    """
    ids = load_ids()
    frames = []
    for semente, s in saidas.items():
        for conj in ("validacao", "teste"):
            if conj not in s["scores"]:
                continue
            y, p = s["scores"][conj]
            sub = ids[(ids["fold"] == fold) & (ids["conjunto"] == conj)].reset_index(drop=True)
            if len(sub) != len(p):
                raise ValueError(f"fold {fold} {conj}: {len(p)} previsões, mas ids_origem tem {len(sub)} linhas")
            orig = ~sub["repetido"].to_numpy(bool)
            frames.append(pd.DataFrame({
                "modelo": modelo, "etapa": etapa, "variante": variante, "fold": fold, "semente": semente,
                "conjunto": conj, "id_origem": sub.loc[orig, cfg.ID_COL].to_numpy(),
                "y": np.asarray(y).ravel()[orig].astype(int), "p": np.round(np.asarray(p, float)[orig], 6)}))
    novo = pd.concat(frames, ignore_index=True)[PRED_COLS]
    path = _arquivo(modelo, etapa, out_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        antigo = pd.read_csv(path)
        chaves = set(zip(novo["variante"], novo["fold"], novo["semente"]))
        antigo = antigo[[k not in chaves for k in zip(antigo["variante"], antigo["fold"], antigo["semente"])]]
        novo = pd.concat([antigo, novo], ignore_index=True)
    novo.sort_values(["variante", "fold", "semente", "conjunto", "id_origem"]).to_csv(path, index=False)
    return path


def carregar(modelo: str, etapa: str, variante: str | None = None,
             out_dir: Path = cfg.REPORTS_PREDICTIONS) -> pd.DataFrame:
    """Lê as predições salvas de (modelo, etapa); `variante` filtra se houver mais de uma."""
    path = _arquivo(modelo, etapa, out_dir)
    if not path.exists():
        raise FileNotFoundError(f"{path} não existe; rode a etapa final correspondente antes")
    df = pd.read_csv(path)
    return df if variante is None else df[df["variante"] == variante].reset_index(drop=True)


# Agregações
def media_sementes(df: pd.DataFrame) -> pd.DataFrame:
    """Média das probabilidades entre as sementes (seed bagging). Devolve o mesmo formato, com semente=0."""
    g = df.groupby(["modelo", "etapa", "variante", "fold", "conjunto", "id_origem"], as_index=False)
    out = g.agg(y=("y", "first"), p=("p", "mean"))
    out["semente"] = 0
    return out[PRED_COLS]


def registrar_bag(modelo: str, variante: str, etapa: str, saidas_por_fold: dict,
                  out_dir: Path = cfg.REPORTS_TABLES) -> pd.DataFrame:
    """Registra em `resultados_<modelo>.csv` a média das sementes como uma etapa própria (`<etapa>_bag`, semente 0).

    `saidas_por_fold[fold][semente]["scores"]` é o que `etapa_final` devolve. Todos os conjuntos (treino,
    validação, teste) usam a média das probabilidades das sementes.
    """
    frames = []
    for fold, por_semente in saidas_por_fold.items():
        sementes = list(por_semente)
        conjuntos = por_semente[sementes[0]]["scores"].keys()
        scores = {c: (por_semente[sementes[0]]["scores"][c][0],
                      np.mean([por_semente[s]["scores"][c][1] for s in sementes], axis=0)) for c in conjuntos}
        frames.append(evaluate_sets(modelo, variante, fold, scores,
                                    hiperparametros={"sementes": sementes}, etapa=f"{etapa}_bag", semente=0,
                                    obs="média das probabilidades das sementes (seed bagging)"))
    df = pd.concat(frames, ignore_index=True)
    save_results(df, out_dir)
    return df


# Análises
def ks_agrupado(df: pd.DataFrame, conjunto: str = "teste") -> float:
    """KS com todos os clientes do conjunto juntos (para `teste`: previsão fora da amostra de todo o dataset)."""
    d = df[df["conjunto"] == conjunto]
    return float(ks_score(d["y"].to_numpy(), d["p"].to_numpy()))


def ks_por_fold(df: pd.DataFrame, conjunto: str = "teste") -> pd.Series:
    d = df[df["conjunto"] == conjunto]
    return d.groupby("fold").apply(lambda g: ks_score(g["y"].to_numpy(), g["p"].to_numpy()), include_groups=False)


def bootstrap_ks(y, p, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]:
    """(KS, limite inferior, limite superior) com bootstrap percentil (reamostra clientes)."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        vals.append(ks_score(y[i], p[i]))
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(ks_score(y, p)), float(lo), float(hi)


def resumo(modelos: dict, conjunto: str = "teste", n_boot: int = 2000) -> pd.DataFrame:
    """Tabela KS/AUROC agrupados (com IC 95% por bootstrap) e KS médio por fold, para cada modelo do dicionário.

    Cada valor é um DataFrame no formato de `carregar` (use `media_sementes` antes, se quiser a média das sementes).
    """
    linhas = []
    for nome, df in modelos.items():
        d = df[df["conjunto"] == conjunto]
        ks, lo, hi = bootstrap_ks(d["y"], d["p"], n_boot)
        porfold = ks_por_fold(df, conjunto)
        linhas.append({"modelo": nome, "ks": ks, "ic95_inf": lo, "ic95_sup": hi,
                       "auroc": float(roc_auc_score(d["y"], d["p"])),
                       "ks_medio_folds": float(porfold.mean()), "dp_folds": float(porfold.std(ddof=1)),
                       "n": len(d)})
    return pd.DataFrame(linhas).set_index("modelo")


def _alinhar(a: pd.DataFrame, b: pd.DataFrame, conjunto: str) -> pd.DataFrame:
    cols = ["fold", "id_origem"]
    da = a[a["conjunto"] == conjunto][cols + ["y", "p"]].rename(columns={"p": "pa"})
    db = b[b["conjunto"] == conjunto][cols + ["p"]].rename(columns={"p": "pb"})
    m = da.merge(db, on=cols, how="inner")
    if len(m) != len(da) or len(m) != len(db):
        raise ValueError("as predições não cobrem os mesmos clientes")
    return m


def comparar(a: pd.DataFrame, b: pd.DataFrame, conjunto: str = "teste", n_boot: int = 2000, seed: int = 0) -> dict:
    """Diferença PAREADA de KS e AUROC (a - b) com bootstrap sobre os clientes (mesma reamostragem nos dois).

    Se o intervalo contém 0, a diferença não se distingue do acaso. `a` e `b` no formato de `media_sementes`.
    """
    m = _alinhar(a, b, conjunto)
    y, pa, pb = m["y"].to_numpy(), m["pa"].to_numpy(), m["pb"].to_numpy()
    rng = np.random.default_rng(seed)
    dk, da_ = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        dk.append(ks_score(y[i], pa[i]) - ks_score(y[i], pb[i]))
        da_.append(roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]))
    return {
        "delta_ks": float(ks_score(y, pa) - ks_score(y, pb)), "ks_ic95": tuple(float(v) for v in np.quantile(dk, [0.025, 0.975]).round(4)),
        "delta_auroc": float(roc_auc_score(y, pa) - roc_auc_score(y, pb)),
        "auroc_ic95": tuple(float(v) for v in np.quantile(da_, [0.025, 0.975]).round(4)), "n": len(y),
    }


def ensemble(modelos: dict, pesos: dict | None = None) -> pd.DataFrame:
    """Média (ponderada) dos RANKS dos modelos, calculados dentro de cada (fold, conjunto).

    Ranks evitam que um modelo mais "confiante" domine, e KS/AUROC só dependem da ordem. A saída tem
    p em [0, 1], mas NÃO é uma probabilidade calibrada (não use para log-loss/MSE).
    """
    pesos = pesos or {k: 1.0 for k in modelos}
    base = None
    for nome, df in modelos.items():
        d = df[["fold", "conjunto", "id_origem", "y", "p"]].copy()
        d["p"] = d.groupby(["fold", "conjunto"])["p"].rank(pct=True) * pesos[nome]
        d = d.rename(columns={"p": nome})
        base = d if base is None else base.merge(d.drop(columns="y"), on=["fold", "conjunto", "id_origem"], how="inner")
    cols = list(modelos)
    out = base[["fold", "conjunto", "id_origem", "y"]].copy()
    out["p"] = base[cols].sum(axis=1) / sum(pesos[c] for c in cols)
    out["modelo"], out["etapa"], out["variante"], out["semente"] = "ensemble", "+".join(cols), "rank", 0
    return out[PRED_COLS]
