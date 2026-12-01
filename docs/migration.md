# Migração do projeto original

O arquivo inicial reunia scripts exploratórios, aplicação PyQt5, gravações CSV, modelos Keras, logs TensorBoard e histórico de um GitLab interno. A reorganização mantém as funcionalidades principais num único pacote, em vez de manter várias cópias da mesma lógica.

| Origem | Novo módulo |
| --- | --- |
| `app.py`, `gui.py`, `test_gui/` | `appwiseware/gui.py`, `appwiseware/__main__.py` |
| `ScriptClasses.py`, `ListasFicheiros.py`, `ScriptArrays.py` | `appwiseware/data.py`, `appwiseware/features.py` |
| `ScriptGrafico.py`, `ScriptGraficoDerivatives.py` | `appwiseware/gui.py`, `appwiseware/features.py` |
| `ScriptStatistics.py` | `appwiseware/features.py` |
| `ScriptLearning.py`, `ScriptLearningGraphs.py`, `ScriptLearningDerivatives.py`, `ScriptLearningImportance.py`, `d_tensorboard.py` | `appwiseware/training.py` |
| `backup_ScriptLearning.py`, `teste5.py`, `teste10.py`, `testefinal.py` | protótipos antigos, substituídos pelo pipeline e pelos testes |
| `Help.txt`, README de modelo GitLab | `README.md`, este documento |

## Alterações de comportamento

- O cabeçalho CSV é identificado pelo seu conteúdo, em vez de saltar um número fixo de linhas. Os erros de registo indicam o ficheiro e a linha.
- Janelas são formadas antes de agrupar os dados, de modo a não ligar amostras de segmentos separados. Cada janela tem uma classe coerente e um tamanho definido pelo utilizador, sem os 40 registos fixos da versão de treino por gráficos.
- A antiga classificação atribuía rótulos por índice da amostra em vez de índice da janela; o novo fluxo associa explicitamente a classe da janela.
- O modelo mantém 49 entradas, cinco saídas e 170 neurónios ocultos; as estatísticas constantes são tratadas explicitamente e a normalização é aprendida no treino.
- A interface foi reconstruída com layouts, lista de janelas selecionáveis, visualização sob pedido e treino em thread separada. Os gráficos de avaliação são guardados em ficheiro, em vez de abertos como janelas bloqueantes.
- As avaliações sobre o conjunto total foram substituídas pela avaliação sobre o conjunto de teste. A configuração e os resultados são guardados com cada modelo.
- Os protótipos não são distribuídos como scripts duplicados. O arquivo RAR original é a cópia histórica.

## Importar dados antigos

1. Conserva uma cópia do RAR original fora do repositório.
2. Copia localmente os CSV originais autorizados para `data/` (sem os adicionar ao Git).
3. Importa as gravações completas na interface ou fornece os caminhos à CLI.
4. Treina um novo modelo. Não mistures os CSV separados por classe com as gravações completas correspondentes.

Os modelos antigos e os logs podem continuar arquivados localmente. Não foi implementada uma conversão de pesos ou reprodução exata das experiências anteriores, devido às correções de pré-processamento e avaliação.
