<div align="center">

# 📊 Previsão de Churn com PySpark & MLlib

**Pipeline completo de Machine Learning distribuído para classificação e retenção de clientes**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PySpark](https://img.shields.io/badge/Apache_Spark-MLlib-E25A1C?style=for-the-badge&logo=apachespark&logoColor=white)](https://spark.apache.org/mllib/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](aula_completa.ipynb)
[![Status](https://img.shields.io/badge/Status-Concluído-2ea44f?style=for-the-badge)](#)

</div>

---

## 📌 Introdução do Projeto

Recebemos a demanda de ajudar o time de marketing a prever se um cliente vai cancelar o serviço ou não, pois eles estão notando um problema com o churn.

Nossa proposta para esse problema é criar um modelo de machine learning capaz de fazer a classificação entre clientes que vão cancelar o serviço e os que não vão.

Para isso, vamos utilizar uma base de dados fornecida pelo time de marketing contendo informações sobre esse cliente, como o tipo de serviço que ele contratou, há quanto tempo seu contrato está vigente, etc. Com essas informações, criaremos o modelo.

Utilizaremos o PySpark para fazer isso, principalmente o modo Spark DataFrame SQL e o MLlib. Com essa ferramenta faremos todo o pipeline do machine learning, passando pela etapa de tratamento dos dados, ajuste dos modelos por meio de algoritmos, otimização desses modelos encontrando os melhores hiperparâmetros e, por fim, a validação dos modelos.

Ao final do pipeline, entregaremos um modelo capaz de realizar a classificação de novos clientes entre provável cancelamento do serviço ou não, oferecendo essa previsão. Ou seja, teremos um modelo com tuning, otimizado para o nosso problema.

### 🎯 Etapas da Solução

1. **Engenharia e Tratamento de Dados:** Limpeza, binarização de atributos e *One-Hot Encoding* distribuído via `pivot()`.
2. **Modelagem e Baseline:** Treinamento e avaliação de `Logistic Regression`, `Decision Tree` e `Random Forest`.
3. **Otimização (Tuning):** Busca de hiperparâmetros com `ParamGridBuilder` e validação cruzada (`CrossValidator`).
4. **Entrega em Produção:** Inferência individual em novos clientes com probabilidades calibradas e recomendação de retenção.

---

## ⚙️ Arquitetura do Pipeline & Dados

- **Volume da Base (`dados_clientes.csv`):** `10.348` registros balanceados (`5.174` Churn = *Sim* | `5.174` Churn = *Não*).
- **Divisão Treino / Teste (`SEED = 101`):** `70%` Treino (`7.206` registros) | `30%` Teste (`3.142` registros).
- **Pré-processamento MLlib:**
  - Conversão de colunas categóricas binárias (`Sim`/`Não` $\rightarrow$ `1`/`0`).
  - *One-Hot Encoding* via `groupBy('id').pivot(...)` para `Internet`, `TipoContrato` e `MetodoPagamento`.
  - Vetorização com `VectorAssembler` gerando a coluna `features`.

---

## 🏆 Comparativo de Desempenho dos Modelos

Avaliação realizada no **conjunto de teste (30% — 3.142 registros)** utilizando `MulticlassClassificationEvaluator` e `BinaryClassificationEvaluator` (AUC-ROC):

<div align="center">
  <img src="assets/comparativo_modelos.png" alt="Comparativo de Desempenho dos Modelos" width="100%"/>
</div>

| Ranking | Modelo | Acurácia | F1-Score | Precisão | Recall | AUC-ROC | Status |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 | **Random Forest (Tuning)** | **81.73%** | **81.71%** | **81.92%** | **81.73%** | **0.8914** | **Campeão** |
| 🥈 | Decision Tree (Tuning) | 78.55% | 78.48% | 78.97% | 78.55% | 0.8373 | Otimizado |
| 🥉 | Logistic Regression | 77.50% | 77.48% | 77.60% | 77.50% | 0.8627 | Baseline |
| 4º | Decision Tree | 77.15% | 77.14% | 77.17% | 77.15% | 0.6257 | Padrão |
| 5º | Random Forest | 77.02% | 77.00% | 77.16% | 77.02% | 0.8614 | Padrão |

> **Hiperparâmetros do Modelo Campeão (`Random Forest + CrossValidator`):**  
> `maxDepth = 10` &bull; `maxBins = 32` &bull; `numTrees = 50`

---

## 📉 Matrizes de Confusão & Métricas por Modelo

### 1. Modelo Campeão: Random Forest (Tuning) vs. Decision Tree (Tuning)

<table>
  <tr>
    <td align="center" width="50%">
      <strong>Random Forest — Tuning (Teste)</strong><br/>
      <img src="assets/cm_rfc_cv_teste.png" alt="Matriz de Confusão Random Forest Tuning" width="100%"/><br/>
      <sub><b>Acurácia:</b> 0.8173 | <b>Precisão:</b> 0.7942 | <b>Recall:</b> 0.8541 | <b>F1:</b> 0.8231</sub>
    </td>
    <td align="center" width="50%">
      <strong>Decision Tree — Tuning (Teste)</strong><br/>
      <img src="assets/cm_dtc_cv_teste.png" alt="Matriz de Confusão Decision Tree Tuning" width="100%"/><br/>
      <sub><b>Acurácia:</b> 0.7855 | <b>Precisão:</b> 0.7541 | <b>Recall:</b> 0.8439 | <b>F1:</b> 0.7965</sub>
    </td>
  </tr>
</table>

### 2. Modelos Base (Sem Tuning)

<table>
  <tr>
    <td align="center" width="33%">
      <strong>Logistic Regression (Teste)</strong><br/>
      <img src="assets/cm_lr_teste.png" alt="Matriz de Confusão Logistic Regression" width="100%"/><br/>
      <sub><b>TP:</b> 1256 | <b>TN:</b> 1179 | <b>FP:</b> 400 | <b>FN:</b> 307<br/><b>Acc:</b> 0.7750 | <b>Prec:</b> 0.7585 | <b>Rec:</b> 0.8036 | <b>F1:</b> 0.7804</sub>
    </td>
    <td align="center" width="33%">
      <strong>Decision Tree (Teste)</strong><br/>
      <img src="assets/cm_dtc_teste.png" alt="Matriz de Confusão Decision Tree" width="100%"/><br/>
      <sub><b>Acc:</b> 0.7715 | <b>Prec:</b> 0.7785 | <b>Rec:</b> 0.7556 | <b>F1:</b> 0.7669</sub>
    </td>
    <td align="center" width="33%">
      <strong>Random Forest (Teste)</strong><br/>
      <img src="assets/cm_rfc_teste.png" alt="Matriz de Confusão Random Forest" width="100%"/><br/>
      <sub><b>Acc:</b> 0.7702 | <b>Prec:</b> 0.7513 | <b>Rec:</b> 0.8042 | <b>F1:</b> 0.7769</sub>
    </td>
  </tr>
</table>

<details>
<summary>🔍 <b>Ver Matrizes de Treino e Animações Conceituais (Árvore de Decisão & Floresta Aleatória)</b></summary>
<br/>
<table>
  <tr>
    <td align="center" width="50%">
      <strong>Decision Tree (Treino)</strong><br/>
      <img src="assets/cm_dtc_treino.png" width="90%"/><br/>
      <sub><b>Acc:</b> 0.7917 | <b>Prec:</b> 0.8051 | <b>Rec:</b> 0.7710 | <b>F1:</b> 0.7877</sub>
    </td>
    <td align="center" width="50%">
      <strong>Random Forest (Treino)</strong><br/>
      <img src="assets/cm_rfc_treino.png" width="90%"/><br/>
      <sub><b>Acc:</b> 0.7856 | <b>Prec:</b> 0.7694 | <b>Rec:</b> 0.8169 | <b>F1:</b> 0.7925</sub>
    </td>
  </tr>
</table>
<br/>
<table>
  <tr>
    <td align="center" width="33%">
      <strong>Árvore de Decisão</strong><br/>
      <img src="assets/arvore_decisao.gif" width="100%"/>
    </td>
    <td align="center" width="33%">
      <strong>Validação Cruzada (CV)</strong><br/>
      <img src="assets/arvore_decisao_cv.gif" width="100%"/>
    </td>
    <td align="center" width="33%">
      <strong>Floresta Aleatória</strong><br/>
      <img src="assets/floresta_aleatoria.gif" width="100%"/>
    </td>
  </tr>
</table>
</details>

---

## 🚀 Entrega Final: Previsão de Churn em Novo Cliente

O modelo campeão (`modelo_rfc_tunning`, re-treinado em `100%` da base `dataset_prep`) foi submetido à simulação de um **novo cliente** com perfil de alto risco:
- **Perfil:** `1` mês de contrato (`MesesDeContrato = 1`), cobrança de `R$ 45,31`, Internet `DSL`, Contrato `Mensal`, pagamento via `Boleto Eletrônico`, com `TV a Cabo` e `Streaming de Filmes`, porém **sem** `Segurança Online`, `Backup Online` ou `Suporte Técnico`.

### Resultado da Inferência (`display(HTML(...))` do Notebook)

<div align="center">
  <img src="assets/previsao_churn_card.png" alt="Resultado da Previsão de Churn - Display HTML" width="92%"/>
</div>

| Indicador | Resultado | Interpretação de Negócio |
| :--- | :---: | :--- |
| **Predição Final (`prediction`)** | `1.0` (**CHURN**) | Cliente classificado com alta propensão ao cancelamento |
| **Probabilidade de Cancelamento (1)** | **89.33%** | Risco crítico de evasão no curto prazo |
| **Probabilidade de Permanência (0)** | **10.67%** | Baixa retenção natural sem intervenção |
| **Votação das Árvores (`rawPrediction`)** | `44.66` vs `5.34` | Consenso expressivo entre as 50 árvores do ensemble |
| **Ação Recomendada** | 🎯 **Retenção Proativa** | Contato imediato, revisão de plano e oferta personalizada |

---

## 🛠️ Estrutura e Execução

```bash
# 1. Clonar o repositório
git clone https://github.com/cleberfmodesto/Spark_criando_modelos_de_classificacao.git
cd Spark_criando_modelos_de_classificacao

# 2. Instalar dependências
pip install -r requirements.txt

# 3. Abrir o notebook completo
jupyter notebook aula_completa.ipynb
```

- [`aula_completa.ipynb`](aula_completa.ipynb) — Pipeline completo em PySpark SQL + MLlib, gráficos e cards HTML.
- [`dados_clientes.csv`](dados_clientes.csv) — Base de dados utilizada (`10.348` registros).
- [`assets/`](assets/) — Gráficos comparativos, matrizes de confusão e animações.
