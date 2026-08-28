# Motor Python da krigagem

Este diretorio inicia a migracao gradual do motor R para Python. O app R continua
operacional na raiz do repositorio e nao e chamado pelo codigo Python.

## Motor ativo

O fluxo publico `krigagem.workflow.run_automatic_flow` usa agora o
`kriging_pipeline` fornecido pelo laboratorio. A interface existente foi preservada,
mas os calculos, artefatos e relatorio sao produzidos pelo novo motor. A escala
original e o padrao; `log` e `log1p` dependem de selecao explicita na configuracao
detalhada. A preferencia de 10% a 20% para pepita/patamar participa do escore como
penalizacao suave e nao bloqueia um ajuste melhor fora da faixa.

## Arquitetura do app

O caminho operacional possui uma unica direcao e cada modulo tem uma responsabilidade:

1. `krigagem.ui.layout` monta as paginas estaticas da interface;
2. `krigagem.ui.app` controla sessao, uploads, reatividade e acionamento do fluxo;
3. `krigagem.workflow.automatic` orquestra as 13 etapas publicas;
4. `krigagem.workflow.progress` registra estado, tempo e progresso de cada etapa;
5. `krigagem.workflow.lab_engine` adapta a configuracao tipada ao motor do laboratorio;
6. `kriging_pipeline.pipeline` chama, em ordem, preparacao, diagnostico, modelagem,
   interpolacao em blocos, exportacao e relatorio em `kriging_pipeline.pipeline_stages`;
7. `krigagem.ui.processing_queue` reserva entradas, executa um municipio por vez e
   elimina o workspace antes de liberar o item seguinte.

Antes de cada submissao, `krigagem.hardware` mede nucleos fisicos, nucleos logicos e
RAM disponivel com `psutil`. O perfil basico, intermediario ou avancado define o numero
limitado de workers e o tamanho efetivo dos blocos. Os workers executam somente os
calculos NumPy; progresso, GeoDataFrames e I/O permanecem serializados no fluxo principal.

Dependencias geoespaciais, raster e o motor estatistico sao carregados somente quando
uma sessao ou execucao precisa deles. Ao abrir uma sessao, o motor e pre-aquecido em
segundo plano para que o primeiro clique em executar nao absorva o custo de importacao.
A implementacao da Fase 7 permanece em `krigagem.workflow.legacy` apenas para consulta;
o unico fluxo publico e `krigagem.workflow.run_automatic_flow`.

## Estado da migracao

Fases 1 a 8 implementadas:

- pacote Python isolado;
- configuracao tipada e validada;
- configuracao tipada e defaults operacionais proprios do app Python;
- comando de verificacao da configuracao;
- testes contra hard-code, uso de gabaritos e dependencia de R;
- protecao do `app.R` usado como referencia.
- curvas teoricas Exp, Sph e Gau compativeis com `gstat`;
- fitting Gauss-Newton com pesos `N(h) / h^2`, limite de passo e refit em zero;
- krigagem ordinaria pontual global ou com vizinhanca local deterministica;
- testes de paridade numerica contra referencias independentes do R.
- leitura de GeoPackage, Shapefile e GeoJSON com inventario de camadas;
- selecao obrigatoria da camada em arquivos multicamada;
- limpeza numerica compativel com as convencoes aceitas pelo app R;
- validacao de CRS metrico sem reprojecao automatica;
- resumo e alertas de geometrias vazias, invalidas e coordenadas duplicadas;
- envoltorio convexo e buffer com discretizacao equivalente ao `sf`.
- vizinhanca KNN dirigida, pesos padronizados por linha e Moran global compativeis com `spdep`;
- teste de Moran por randomizacao com esperanca, variancia, z-score e p-value unilateral;
- preparacao auditavel das amostras do semivariograma sem remover duplicatas da base;
- distancias minima/maxima, cutoff e sugestao do numero de classes;
- semivariograma experimental classico com classes e limites compativeis com `gstat`;
- conversao direta das classes experimentais para o fitting migrado na Fase 2.
- diagnostico descritivo da variavel com outliers apenas sinalizados pelo criterio IQR;
- transformacoes `original`, `log` e `log1p` com as mesmas restricoes do app R;
- folds espaciais por k-means com escala, semente, inicializacao e algoritmo compativeis com R;
- validacao cruzada fora do fold para Exp/Sph/Gau com cobertura, vies, MAE, RMSE,
  correlacao, R2, erros padronizados, ranking e recomendacao auditavel;
- retorno a escala original com inversao simples, variancia lognormal e smearing de Duan
  calculado exclusivamente com residuos fora do fold;
- diagnostico residual nas escalas de modelagem e original, normalidade e Moran residual;
- anisotropia direcional avaliada somente quando o Moran residual ativa o criterio tecnico,
  sem aplicar qualquer correcao anisotropica automaticamente.
- grade raster quadrada com resolucao exata, alinhamento deterministico e centros de celula
  na mesma ordem usada pelo fluxo `terra`;
- mascara vetorial ou raster preparada no CRS metrico de modelagem, com reprojecao e
  reamostragem explicitas apenas dentro do modulo raster;
- area de predicao pelo buffer, recorte por mascara e preservacao transparente de `NoData`;
- krigagem ordinaria raster em blocos, com resultado invariante ao tamanho do bloco,
  progresso e status de celulas sem estimativa;
- processamento paralelo com fila limitada ao numero de workers, perfil de hardware e
  parametros efetivos registrados no manifesto;
- grades tecnicas acima de `max_celulas_grid_vetorial` deixam de gerar GeoPackage e CSV
  massivos; os GeoTIFFs finais continuam completos e a omissao fica auditada;
- produtos nas escalas de modelagem e original, incluindo variancia lognormal e smearing;
- leitura e escrita atomica de GeoTIFF `float64`, DEFLATE, `PREDICTOR=3` e `NoData=-99999`;
- nomes compativeis `krigagem_<identificador>.tif` e
  `krigagem_<identificador>_recorte_mascara.tif`.
- fluxo automatico unico com 13 etapas, callbacks de progresso e preservacao dos
  resultados ja concluidos quando uma etapa falha;
- escolha auditavel da transformacao, do menor `k` conectado, das classes do
  semivariograma e do modelo recomendado por validacao cruzada;
- ajuste automatico Exp/Sph/Gau com parametros iniciais robustos equivalentes ao R;
- `status_fluxo_automatico.csv` e `decisoes_fluxo_automatico.csv` atualizados
  atomicamente durante toda a execucao;
- relatorio tecnico HTML autocontido com tabelas limitadas e rolagem;
- pacote ZIP final com `entrega/`, `arquivos_tecnicos/`, `MANIFESTO.csv`,
  `LEIA_ME.txt` e `AMBIENTE_PYTHON.txt`, validado antes de substituir o pacote anterior;
- o manifesto inclui somente arquivos produzidos pela execucao atual, com tamanho,
  data e MD5, sem incorporar resultados antigos da pasta.
- interface Shiny for Python com os modos `Execucao automatica` e `Passo a passo`;
- upload seguro de GeoPackage, GeoJSON e Shapefile com reconstrucao dos sidecars;
- deteccao de camadas de pontos, camadas de mascara e variaveis numericas;
- configuracao da resolucao raster e mascara opcional antes da execucao;
- pre-analise da entrada, estados de bloqueio e acompanhamento das 13 etapas;
- pagina de resultados com metricas, previa transparente do raster, auditoria e
  download do pacote final;
- os dois modos da interface chamam exclusivamente
  `krigagem.workflow.run_automatic_flow`, sem duplicar regras geoestatisticas.
- pagina `Fila de Processamento` com arquivo, projeto, status e tempo de cada item;
- o botao de configuracao cria um snapshot independente e adiciona o trabalho a fila,
  permitindo preparar outros municipios enquanto o motor esta ocupado;
- um unico `extended_task` consome os itens pendentes na ordem de envio e associa
  progresso, resultado, previa e download pelo identificador do trabalho;
- o item em execucao possui cronometro, ETA da etapa e ETA total atualizados a cada
  segundo; pesos das 13 etapas e progresso por celulas recalibram as estimativas sem
  adicionar trabalho ao motor;
- depois de cada sucesso ou falha, GeoDataFrames e raster de previa sao liberados,
  `gc.collect()` e executado e todo o workspace temporario e removido;
- nas execucoes concluidas, somente o pacote final e uma previa SVG compacta permanecem
  durante a sessao. A fila nao depende de Celery, Redis ou outro servico externo.

Os adaptadores QGIS/ArcGIS ainda nao foram implementados. O app R continua operacional
e preservado como caminho de rollback enquanto a interface Python e validada com dados
oficiais do laboratorio.

## Ambiente local

```powershell
cd "Z:\01_Espaco_Usuarios\01_Espaco_Usuarios\11_Bruno\App Krig Py"
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe -m krigagem check-config
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m krigagem.ui.launcher --open
```

Sem abrir o navegador automaticamente, acesse `http://127.0.0.1:8768` depois de
executar `.\.venv\Scripts\python.exe -m krigagem.ui.launcher`. Essa forma deve ser
preferida quando o ambiente virtual esta na unidade de rede `Z:`; o entry point
`krigagem-ui` permanece disponivel para instalacoes locais. Durante o desenvolvimento,
o inicializador `apps\app.py` continua disponivel para o comando `shiny run`.

Quando `uv` estiver disponivel, o mesmo projeto podera usar `uv sync --extra test`.
Como o repositorio esta em uma unidade de rede, gere pacotes em uma pasta local:

```powershell
$destino = Join-Path $env:TEMP "krigagem-build"
.\.venv\Scripts\uv.exe build --out-dir $destino
```

## Validacao de desempenho

Em 24/08/2026, a base oficial de Goiania com 3.479 amostras classificou a maquina de
teste como perfil intermediario: 4 nucleos fisicos, 4 workers e blocos de 20.000
celulas. A 50 m, a etapa Krigagem caiu de 32,64 s no modo sequencial para 17,24 s no
modo adaptativo, com GeoTIFFs exatamente iguais. A 10 m, 17.596.625 celulas validas
foram estimadas sem falhas em 6 min 40 s de ponta a ponta; a etapa Krigagem levou
5 min 09 s. O resultado esta em
`output/benchmark_goiania_10m_adaptativo_20260824_154056/`.

A fila foi validada com dois GeoPackages reais processados sequencialmente pelo motor.
O workspace do primeiro foi removido antes do segundo, e os dois ZIPs e duas previas
permaneceram isolados. A suite completa passou com 128 testes.

## Proxima parte

Adaptadores QGIS/ArcGIS somente depois da validacao da interface com dados oficiais.

Os dados e resultados de regressao devem permanecer em `tests/` ou
`regression_reference/`. O codigo em `src/` nunca pode le-los em producao.
