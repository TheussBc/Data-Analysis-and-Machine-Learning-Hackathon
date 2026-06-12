# Data Analysis and Machine Learning - House Prices

Este projeto foi desenvolvido como atividade de análise de dados e Machine Learning utilizando o dataset **House Prices - Advanced Regression Techniques**, com o objetivo de analisar características de imóveis e construir modelos capazes de prever o preço de venda das casas.

O trabalho contempla etapas de análise exploratória, tratamento de dados, engenharia de atributos, aprendizagem supervisionada, aprendizagem não supervisionada e geração de arquivo de submissão.

---

## Objetivo do Projeto

O principal objetivo é compreender quais características mais influenciam o preço de venda de imóveis e aplicar técnicas de Machine Learning para:

* prever o preço de venda dos imóveis;
* classificar imóveis entre preço alto e preço baixo;
* identificar grupos de casas com características semelhantes;
* reduzir a dimensionalidade dos dados para visualização;
* encontrar padrões de associação entre características;
* detectar imóveis com comportamento fora do padrão.

---

## Dataset

O dataset utilizado é o **House Prices - Advanced Regression Techniques**, composto por informações de imóveis vendidos em Ames, Iowa, nos Estados Unidos.

Arquivos utilizados no projeto:

```text
train.csv
test.csv
sample_submission.csv
data_description.txt
submission_house_prices_refeito.csv
avaliacao_c3_matheus_pires_vitor_cavassani.ipynb
```

A base de treino possui:

```text
1460 linhas
81 colunas
```

A base de teste possui:

```text
1459 linhas
80 colunas
```

A variável alvo do projeto é:

```text
SalePrice
```

Essa variável representa o preço de venda do imóvel em dólares.

---

## Tecnologias e Bibliotecas Utilizadas

O projeto foi desenvolvido em Python, utilizando as seguintes bibliotecas:

```text
pandas
numpy
matplotlib
scikit-learn
```

Principais módulos utilizados:

```text
LinearRegression
LogisticRegression
StandardScaler
Pipeline
KMeans
PCA
LocalOutlierFactor
train_test_split
```

---

## Etapas do Projeto

## 1. Análise Exploratória de Dados

Na primeira etapa, foi feita uma análise geral da estrutura do dataset, incluindo:

* quantidade de linhas e colunas;
* tipos de variáveis;
* variáveis numéricas e categóricas;
* valores ausentes;
* distribuição da variável alvo `SalePrice`;
* correlações entre variáveis numéricas e o preço de venda;
* identificação inicial de outliers.

Durante a análise, foi observado que algumas variáveis possuem muitos valores ausentes, como:

```text
PoolQC
MiscFeature
Alley
Fence
MasVnrType
FireplaceQu
LotFrontage
```

Em muitos casos, os valores ausentes indicam a ausência de determinada característica, como imóvel sem piscina, sem garagem, sem porão, sem cerca ou sem lareira.

Também foi identificado que a variável `SalePrice` apresenta assimetria à direita, pois existem imóveis com valores muito acima da maioria. Por isso, foi aplicada a transformação logarítmica `log1p(SalePrice)` na etapa de modelagem.

---

## 2. Engenharia de Atributos

Foram criadas novas variáveis para melhorar a representação dos imóveis e auxiliar os modelos de Machine Learning.

Principais features criadas:

```text
TotalSF
TotalBathrooms
HouseAge
RemodelAge
HasGarage
HasBsmt
HasFireplace
HasPool
PorchArea
OverallScore
```

Essas variáveis resumem informações importantes, como área total, quantidade total de banheiros, idade do imóvel, presença de garagem, presença de porão, presença de lareira, presença de piscina e pontuação geral do imóvel.

---

## 3. Aprendizagem Supervisionada - Regressão

O objetivo da regressão foi prever o preço de venda dos imóveis.

Foram criados dois modelos:

### Modelo Baseline

Modelo simples baseado em poucas variáveis:

```text
YrSold
MoSold
LotArea
BedroomAbvGr
```

Resultados do baseline:

```text
RMSE: 84757.55
MAE: 56209.15
R²: 0.0634
RMSLE: 0.4072
```

### Modelo com Feature Engineering

Modelo de Regressão Linear Múltipla utilizando tratamento de dados, variáveis categóricas codificadas e novas features.

Resultados obtidos:

```text
RMSE: 23433.06
MAE: 15225.91
R²: 0.9284
RMSLE: 0.1381
```

O modelo com engenharia de atributos apresentou desempenho muito superior ao baseline, mostrando que o tratamento dos dados e a criação de novas variáveis contribuíram significativamente para a previsão dos preços.

---

## 4. Geração do Arquivo de Submissão

Após a validação do modelo, foi treinado um modelo final com toda a base `train.csv` e aplicado sobre a base `test.csv`.

O arquivo final gerado foi:

```text
submission_house_prices_refeito.csv
```

Esse arquivo contém as previsões de preço para os imóveis da base de teste, seguindo o formato do `sample_submission.csv`.

---

## 5. Aprendizagem Supervisionada - Classificação

Além da regressão, também foi criado um problema de classificação.

A variável `SalePrice` foi transformada em uma variável binária chamada `HighPrice`:

```text
0 = preço baixo ou igual à mediana
1 = preço alto, acima da mediana
```

A mediana utilizada foi:

```text
163000
```

Modelo utilizado:

```text
Regressão Logística
```

Resultados da classificação:

```text
Accuracy: 0.8938
Precision: 0.8912
Recall: 0.8973
F1-score: 0.8942
ROC-AUC: 0.9649
```

O modelo apresentou bom desempenho na separação entre imóveis de preço alto e preço baixo.

---

## 6. Aprendizagem Não Supervisionada - Clusterização

Foi utilizado o algoritmo **K-Means** para agrupar imóveis semelhantes.

Variáveis utilizadas na clusterização:

```text
OverallQual
OverallCond
GrLivArea
TotalSF
GarageCars
GarageArea
TotalBathrooms
HouseAge
LotArea
```

A quantidade escolhida foi:

```text
3 clusters
```

Os clusters separaram os imóveis em grupos com diferentes perfis de qualidade, área, idade, garagem e preço médio.

---

## 7. Redução de Dimensionalidade com PCA

O PCA foi aplicado para reduzir as variáveis selecionadas para duas componentes principais, facilitando a visualização dos grupos formados pela clusterização.

Resultado da variância explicada:

```text
PC1: 49,41%
PC2: 14,43%
Total: 63,84%
```

A visualização em duas dimensões ajudou a observar a separação dos grupos de imóveis.

---

## 8. Regras de Associação com Apriori

Foi aplicada uma análise de associação para encontrar padrões entre características dos imóveis.

Foram criadas categorias como:

```text
FaixaPreco
Qualidade
Area
Garagem
Lareira
Neighborhood
SaleCondition
```

As regras foram avaliadas com métricas como:

```text
suporte
confiança
lift
```

Um exemplo de padrão observado foi a associação entre imóveis de qualidade alta e preço alto.

---

## 9. Detecção de Outliers

Foi utilizado o algoritmo **Local Outlier Factor** para identificar imóveis com comportamento diferente dos demais.

Quantidade de outliers identificados:

```text
73 imóveis
```

Esses imóveis podem representar casas com características incomuns, como área muito elevada, preço muito alto, lote diferenciado ou combinação incomum de atributos.

---

## Principais Conclusões

A análise mostrou que o preço de venda de um imóvel é influenciado por diversos fatores, e não apenas por uma única variável.

As características mais relevantes observadas foram:

```text
OverallQual
GrLivArea
GarageCars
GarageArea
TotalBsmtSF
1stFlrSF
FullBath
TotRmsAbvGrd
YearBuilt
YearRemodAdd
```

O modelo de regressão com engenharia de atributos apresentou bom desempenho, alcançando R² de aproximadamente 0.9284 na base de validação.

As técnicas não supervisionadas complementaram a análise ao permitir a identificação de grupos, padrões de associação e imóveis fora do padrão.

---

## Como Executar o Projeto

1. Clone este repositório:

```bash
git clone <url-do-repositorio>
```

2. Acesse a pasta do projeto:

```bash
cd Data-Analysis-and-Machine-Learning-Hackathon
```

3. Instale as dependências:

```bash
pip install pandas numpy matplotlib scikit-learn
```

4. Abra o notebook:

```bash
jupyter notebook avaliacao_c3_matheus_pires_vitor_cavassani.ipynb
```

5. Execute as células em sequência.

---

## Observação sobre os Arquivos

Para o notebook funcionar corretamente, os arquivos devem estar na raiz do projeto ou em uma pasta chamada `data`.

Nomes esperados:

```text
train.csv
test.csv
sample_submission.csv
data_description.txt
```

Caso os arquivos estejam com nomes como `train(1).csv` ou `test(1).csv`, recomenda-se renomeá-los para `train.csv` e `test.csv`.

---

## Autores

Projeto desenvolvido por:

```text
Matheus Pires
Vitor Cavassani
```
