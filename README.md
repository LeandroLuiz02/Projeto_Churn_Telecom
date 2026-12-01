# Projeto Churn Telecom (IF702 – Redes Neurais)

## Integrantes
* João Victor Nobre de Medeiros Santos
* José Clebson de Souza Oliveira
* Leandro Luiz de Lima Freitas 
* Tomás Nascimento Santos

Previsão de churn com redes neurais e modelos de comparação, na base de telecom do Kaggle (7.043 clientes, 19 variáveis, 26,5% de churn). Métrica principal: **KS**. Etapas feitas: **EDA, particionamento 50/25/25 em 4 folds, pré-processamento, métricas compartilhadas, MLP (PyTorch), XGBoost, TabPFN v2, KAN de referência, ChebyshevKAN (TabKAN), Mitra, STab e análise das predições (IC por bootstrap e ensembles)**.

## Resultados (teste, 4 folds × 3 sementes)

Média das 3 sementes em cada fold; depois média ± desvio **entre os 4 folds**.

| Modelo | KS teste | AUROC teste | Notebook |
|---|---|---|---|
| TabPFN v2 | 0,547 ± 0,014 | 0,850 | `07_tabpfn` |
| XGBoost | 0,546 ± 0,017 | 0,846 | `06_xgboost` |
| STab | 0,544 ± 0,021 | 0,844 | `11_stab` |
| Mitra | 0,543 ± 0,016 | 0,848 | `10_mitra` |
| MLP | 0,542 ± 0,021 | 0,843 | `05_mlp` |
| TabKAN (ChebyshevKAN) | 0,540 ± 0,021 | 0,842 | `09_tabkan` |
| KAN | 0,535 ± 0,019 | 0,841 | `08_kan` |

Leitura: a diferença entre os 5 primeiros (0,542 a 0,547) é menor que o desvio entre folds (0,014 a 0,021). O que mais move o KS é **qual parte dos clientes cai no teste** (o Fold 1 é o mais difícil e o Fold 2 o mais fácil para todos os modelos), não o modelo. Os intervalos de confiança e as comparações pareadas por bootstrap estão em `11_predicoes_ensemble.ipynb`.

## Estrutura

```text
Projeto_Churn_Telecom/
├── data/
│   ├── raw/          # CSV original. NUNCA é alterado
│   ├── interim/      # intermediários (gerados por código)
│   └── processed/    # X_*/y_* por fold (brutos), ids_origem.csv, manifesto.json (versionados: todos usam os mesmos folds)
│       ├── neural/ neural_faixas/ arvore/   # pré-processados por fold + params_fold*.json
├── notebooks/
│   ├── 00_configuracao_ambiente.ipynb    # setup VS Code/Colab
│   ├── 01_analise_inicial_dados.ipynb    # visão estrutural do dataset
│   ├── 02_particionamento_dados.ipynb    # 50/25/25 em 4 folds, oversampling, verificações, salvar
│   ├── 03_eda_treino_fold1.ipynb         # EDA só no treino do Fold 1
│   ├── 04_preprocessamento.ipynb         # imputação, faixas, one-hot, Min-Max (ajustados só no treino)
│   ├── 05_mlp.ipynb                      # MLP: escada de evolução E0→E4 (Optuna, 4 folds × 3 sementes)
│   ├── 06_xgboost.ipynb                  # XGBoost: escada E0→E3 (Optuna, 4 folds × 3 sementes)
│   ├── 07_tabpfn.ipynb                   # TabPFN v2: escada E0→E4 (sem busca; varia a entrada)
│   ├── 08_kan.ipynb                      # KAN: referência E0 e grade de 5 intervalos (E1), 4 folds
│   ├── 09_tabkan.ipynb                   # TabKAN: ChebyshevKAN, Mixer e busca Optuna (E0→E4)
│   ├── 10_mitra.ipynb                    # Mitra (AutoGluon): zero-shot, 4 folds × 3 sementes
│   ├── 11_stab.ipynb                     # STab: Transformer tabular, escada E0→E3
│   └── 11_predicoes_ensemble.ipynb       # KS fora da amostra, IC por bootstrap, comparação pareada e ensembles
├── src/
│   ├── config.py         # caminhos, semente, colunas, rotação dos folds
│   ├── data_loader.py    # leitura do CSV original
│   ├── split_data.py     # particionamento, verificações, salvar/carregar
│   ├── preprocess.py     # pré-processamento por fold sem vazamento, verificações
│   ├── metrics.py        # KS, AUROC, MSE... e formato ÚNICO de resultados (todos os modelos)
│   ├── predicoes.py      # probabilidades salvas (reports/predictions/), bootstrap, comparação pareada, ensembles
│   ├── graficos.py       # gráfico do teste nos 4 folds a partir das probabilidades salvas
│   ├── mlp.py            # motor do MLP: rede, treino, parada antecipada, Optuna
│   ├── xgb.py            # motor do XGBoost: categóricas nativas, parada antecipada, Optuna
│   ├── tabpfn_model.py   # motor do TabPFN v2: contexto, variantes de entrada, registro
│   ├── kan.py            # motor da KAN: splines lineares, treino e parada antecipada
│   ├── tabkan.py         # camadas de Chebyshev em PyTorch (ChebyshevKAN e Mixer)
│   ├── chebyshev_busca.py# busca Optuna da ChebyshevKAN (Fold 1)
│   ├── mitra_model.py    # motor do Mitra (AutoGluon): contexto, variantes de entrada, registro
│   └── stab_model.py     # motor do STab: tokens por coluna, atenção, gate por canal, Optuna
├── reports/{figures,tables,predictions}/
└── logs/
```

Regra de ouro: **lógica em `src/`, notebooks só chamam e mostram**. Assim o mesmo código roda no VS Code, no Colab e no terminal.

## Como rodar

**VS Code / local**
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.split_data                               # (opcional) regenera os folds pelo terminal
python -m src.preprocess                               # (opcional) regenera os dados pré-processados
```
Ordem dos notebooks: 00 a 04 preparam os dados (já estão versionados em `data/processed/`); 05 a 11 podem ser rodados em qualquer ordem, mas o `11_predicoes_ensemble` só lê as probabilidades que as etapas finais já gravaram em `reports/predictions/`, então rode antes os notebooks cujos modelos você quer comparar.

**Colab**: abra `notebooks/00_configuracao_ambiente.ipynb`, troque `REPO_URL` e rode a primeira célula (clona, instala e entra na pasta). Depois use `git pull` para pegar o trabalho do grupo; para enviar, faça commit/push pelo próprio Colab (com token) ou baixe o notebook e commite pelo VS Code. **TabPFN e Mitra precisam de GPU** (Ambiente de execução > T4 GPU); o Mitra instala o AutoGluon na própria célula de setup do notebook 10.

## Particionamento

Esquema de divisão dos dados (50% treino / 25% validação / 25% teste por classe), repetido em **4 folds** em rotação:
- Cada classe é dividida em 4 blocos estratificados de 25%. Em cada fold, **treino = 2 blocos, validação = 1 bloco e teste = 1 bloco**: fold 1 → treino=1+2, val=3, teste=4; fold 2 → 2+3 / 4 / 1; fold 3 → 3+4 / 1 / 2; fold 4 → 4+1 / 2 / 3. Todo registro é teste (e validação) em exatamente um fold.
- Oversampling (repetição aleatória da classe minoritária) **depois** de montar os conjuntos e **só em treino e validação** → 50%/50%. Repetir antes de dividir colocaria cópias da mesma linha em conjuntos diferentes. O treino tem ~3.520 clientes e vira ~5.175 linhas; a validação tem ~1.760 clientes e vira ~2.590 linhas.
- Teste: linhas originais, sem repetição, proporção real (~26,5% de churn).
- `ids_origem.csv` rastreia cada linha (`id_origem` = linha no CSV original; `repetido` marca as cópias).
- Os `X_*` guardam features **brutas**. Imputação, codificação e normalização devem ser **ajustadas no treino** de cada fold e aplicadas em validação/teste.
- `SEED = 42` (`src/config.py`): não mudar depois que os experimentos começarem.

## Pré-processamento (`python -m src.preprocess`)

Tudo que é aprendido (categorias, min/max, quartis das faixas) é ajustado **só nas linhas originais do treino** de cada fold e aplicado em validação/teste. Nada é removido nem recortado em validação/teste.
- `TotalCharges` ausente → 0 (todos têm `tenure == 0`). Sem remoção de duplicadas e sem capping (a EDA não achou outliers).
- Variantes: `neural` (one-hot + Min-Max), `neural_faixas` (+ faixas de `tenure`/`MonthlyCharges`), `arvore` (só imputação, categóricas como texto).
- Parâmetros auditáveis em `data/processed/<variante>/params_fold*.json`.

```python
from src.preprocess import load_preprocessed
X_tr, y_tr = load_preprocessed(1, "treino", "neural")
```

## Carregar os dados brutos particionados

```python
from src.split_data import load_partition
X_tr, y_tr = load_partition(1, "treino")
X_va, y_va = load_partition(1, "validacao")
X_te, y_te = load_partition(1, "teste")
```

## Protocolo experimental

- **Escolhas** (hiperparâmetros, variante, etapa) usam **só o KS de validação** (desempate: AUROC de validação). O teste é registrado ao lado, nunca usado para escolher.
- **Busca de hiperparâmetros só no Fold 1** (Optuna, 100 tentativas, objetivo: KS de validação). As 5 melhores tentativas são reavaliadas com 3 sementes e a de maior KS médio é a escolhida. A configuração é retreinada nos Folds 1 a 4, com 3 sementes cada, e reportamos média ± desvio **entre folds** (a média das sementes é feita dentro de cada fold).
- **Escada de evolução:** cada modelo registra etapas `E0, E1, ...` e muda uma coisa por vez. KS, AUROC, MSE e a matriz de confusão são registrados; recall, precisão e F1 usam o limiar fixo 0,5 e não guiam nenhuma escolha.
- **Limitação conhecida:** como a busca é só no Fold 1, os blocos de teste dos Folds 2 a 4 foram vistos como treino ou validação durante a busca. Os pesos de cada modelo nunca veem o teste do próprio fold, mas **só o teste do Fold 1 é totalmente limpo**. A média dos 4 folds mede a robustez; não é uma estimativa independente. Para eliminar a ressalva seria preciso uma busca aninhada (uma por fold), com custo ~4 vezes maior.
- **MSE e log-loss do teste** não são comparáveis aos da validação: os modelos treinam com 50% de churn e o teste tem ~26,5%. KS e AUROC dependem só da ordem dos scores e não sofrem com isso.

## Registro de resultados e evolução para os modelos

Todo modelo salva em `reports/tables/resultados_<modelo>.csv` pelo mesmo formato (`src/metrics.py`). A chave de cada linha é
`modelo, etapa, variante, fold, semente, conjunto`:
- **`etapa`**: degrau da escada para registrar o desempenho de forma evolutiva, ex.: `E0_baseline`, `E1_faixas`, ...
  O primeiro modelo usa **todas as variáveis**; cada mudança vira uma etapa nova. O prefixo `E<n>` define a ordem nos gráficos. Etapas com sufixo `_bag` são a média das 3 sementes (seed bagging) e não são degraus da escada.
- **`semente`**: semente do treino. `summarize_folds` faz a média das sementes dentro de cada fold e só então calcula média ± desvio entre folds.
- As probabilidades de validação e teste das etapas finais ficam em `reports/predictions/<modelo>_<etapa>.csv.gz` (ver `src/predicoes.py`).

```python
from src.metrics import evaluate_sets, save_results, load_results, summarize_folds, plot_evolution
res = evaluate_sets("xgboost", "arvore", fold=1, scores={...}, etapa="E0_baseline", semente=42)
save_results(res)
plot_evolution(load_results(), "xgboost", metric="ks", fold=1)
```

## MLP (`notebooks/05_mlp.ipynb`)

Escada: E0 (rede pequena, todas as variáveis) → E1 (+faixas) → E2/E3 (busca Optuna em `neural`/`neural_faixas`, 100 tentativas, perda cross-entropy vs MSE como hiperparâmetro)
→ E4 (melhor configuração em 4 folds × 3 sementes). A busca leva ~15–40 min por variante em CPU e **retoma** se for interrompida (estudos em `models/optuna/`, fora do Git).
Os CSV/JSON de `reports/tables/` são versionados.

Resultados (KS de validação / teste, Fold 1, média de 3 sementes): E0 0,512 / 0,514 · E1 0,515 / 0,529 · E2 0,521 / 0,491 · E3 0,525 / 0,520. **E4 (4 folds): KS de teste 0,542 ± 0,021, AUROC 0,843 ± 0,010**; por fold: 0,520 / 0,562 / 0,558 / 0,529. A média das sementes (`E4_final_4folds_bag`) dá 0,545 ± 0,023.

Configuração final (E3): 1 camada oculta de 71 neurônios, ReLU, SGD com momento 0,9 (taxa 0,019), lote 32, entropia cruzada, L2 de 0,0002, parada antecipada (paciência 20).

O que se observou:
- As faixas de `tenure`/`MonthlyCharges` foram o único efeito repetido nas 3 sementes no teste (+0,015 no Fold 1).
- A busca subiu a validação, mas não o teste (E2 ficou abaixo do E0): escolher o melhor de 100 tentativas num só fold premia a sorte. As 5 melhores tentativas diferem só 0,005 de KS.
- Perda: no teste controlado (configuração final, 4 folds × 3 sementes, só validação), cross-entropy − MSE = −0,0006 ± 0,0018, sem diferença. Agendador de taxa (cosseno, platô) e AdamW também não melhoraram a validação.
- A rede sobreajusta cedo: a melhor época de validação fica entre a 1ª e a 7ª (em média 2,5), e a parada antecipada é quem controla o treino.

O notebook tem gráficos do teste nos 4 folds (KS, ROC, ganho acumulado, calibração, matrizes de confusão, curvas de aprendizagem) em `reports/figures/mlp_*.png`.

## XGBoost (`notebooks/06_xgboost.ipynb`)

Escada: E0 (padrão da biblioteca, `arvore` com categóricas nativas) → E1 (Optuna em `arvore`) → E2 (Optuna em `neural`, one-hot)
→ E3 (melhor entre E1/E2 pelo KS de validação, 4 folds × 3 sementes). Parada antecipada pela log-loss de validação (paciência 20).
Roda em ~3 min em CPU. **E3: KS de teste 0,546 ± 0,017, AUROC 0,846.** O retreino com treino + validação (`E4_retreino_4folds`) foi registrado como checagem e **não foi adotado**: na validação deu −0,004.

## TabPFN v2 (`notebooks/07_tabpfn.ipynb`)

Transformer pré-treinado: o treino entra como contexto, sem gradiente e sem busca de hiperparâmetros. A escada varia a entrada:
E0 (`neural`) → E1 (`arvore`, categóricas nativas) → E2 (contexto sem as cópias do oversampling) → E3 (32 membros no ensemble)
→ E4 (melhor pelo KS de validação, 4 folds × 3 sementes). **E4: KS de teste 0,547 ± 0,014, AUROC 0,850.** Tirar as cópias do contexto foi o maior ganho (+0,040 de KS de validação no Fold 1).
- A versão é fixada em **v2** (`ModelVersion.V2`). Os pesos do v2 baixam do HuggingFace sem token; as versões 2.5+ (padrão do pacote) exigem licença.
- **Colab com GPU** (T4) recomendado. Em CPU é muito lenta (principalmente com 32 membros no ensemble).

## KAN (`notebooks/08_kan.ipynb`)

A etapa `E0_baseline` usa a variante `neural`, uma camada oculta de 10 unidades e splines lineares com três intervalos, rodada nos 4 folds com a semente 42. A parada antecipada seleciona a época pela perda de validação, com paciência de 15 épocas. A etapa `E1_grade5` compara cinco intervalos com os três da referência: a grade mais fina piorou o KS de validação nos 4 folds, então ficam os três intervalos. A etapa `final_teste` roda a referência com 3 sementes e registra o teste: **KS 0,535 ± 0,019, AUROC 0,841**. Resultados em `reports/tables/resultados_kan.csv`.

## TabKAN (`notebooks/09_tabkan.ipynb`)

A E0 usa uma ChebyshevKAN local de grau 3 com o protocolo da KAN (variante polinomial do [TabKAN](https://github.com/aseslamian/TabKAN)), com 3 sementes nos 4 folds. As etapas seguintes testam a versão Mixer: o Mixer colapsou (E1, KS de validação 0,145) porque a primeira LayerNorm deixava a entrada em quase dois níveis; sem ela (E2) voltou para 0,529, e com pooling ponderado (E3) ficou em 0,531. A E4 faz 100 tentativas Optuna na ChebyshevKAN no Fold 1 e reavalia as 5 finalistas com 3 sementes; a E0 foi mantida. **Final (ChebyshevKAN da E0): KS de teste 0,540 ± 0,021, AUROC 0,842.** Tempos, parâmetros e KS do Mixer em `reports/tables/09_mixer_comparacao.csv`; curvas de ganho no teste em `reports/tables/09_ganhos_teste.csv`.

## Mitra (`notebooks/10_mitra.ipynb`)

Transformer pré-treinado em dados sintéticos (AutoGluon), com a mesma ideia do TabPFN: usa o treino como contexto, sem busca de hiperparâmetros, com opção de fine-tuning (não rodado nas 4 rodadas, ~36 min por rodada na T4). Na T4 o AutoGluon reduz o contexto para 2.048 linhas por falta de memória. A escada varia a entrada (codificação, contexto sem as cópias). **Final (zero-shot, one-hot com Min-Max, contexto sem as cópias): KS de teste 0,543 ± 0,016, AUROC 0,848.** Colab com GPU.

## STab (`notebooks/11_stab.ipynb`)

Transformer tabular como ensinado nos slides da disciplina (token por coluna, atenção entre colunas, gate por canal, sem [CLS]); não é o STab do paper. Escada: E0 (padrão) → E1 (Optuna no Fold 1) → ablação sem o gate e variante com faixas → E3 final em 4 folds × 3 sementes. **KS de teste 0,544 ± 0,021, AUROC 0,844.** Sem o gate o KS de validação caiu 0,009, dentro do ruído entre sementes; o gate ficou perto de 0,5 em todas as colunas, e o modelo completo foi mantido.

## Predições e ensembles (`notebooks/11_predicoes_ensemble.ipynb`)

Usa as probabilidades gravadas em `reports/predictions/` (não treina nada). Os testes dos 4 folds particionam o dataset, então juntar os 4 testes dá uma previsão fora da amostra para cada um dos 7.043 clientes. O notebook calcula o KS agrupado com IC de 95% por bootstrap, a comparação pareada entre modelos e ensembles por média de ranks, com pesos iguais (nada é escolhido com o teste). No KS, nenhuma diferença entre modelos é significativa; no AUROC, o TabPFN supera MLP (+0,005) e XGBoost (+0,004).

## Dependências extras

`requirements.txt` cobre MLP, XGBoost e TabPFN. O Mitra usa o AutoGluon, instalado na primeira célula do `10_mitra.ipynb` (Colab).