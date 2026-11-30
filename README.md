# Pesquisa e Desenvolvimento em Visão Computacional para Reconstrução da Altura da Bola

## 1. Visão Geral

Este repositório reúne códigos, experimentos e materiais desenvolvidos em uma atividade de Pesquisa e Desenvolvimento (P&D) voltada à aplicação de visão computacional, aprendizado profundo e modelagem física para extração de informações quantitativas de movimento a partir de vídeo.

O estudo utiliza vídeos de tênis como ambiente experimental para investigar a reconstrução aproximada da componente vertical da trajetória de uma bola, isto é, sua altura ao longo do tempo.

> **Nota sobre o escopo:** O objetivo não é realizar uma reconstrução tridimensional completa da trajetória. A proposta é investigar uma abordagem simplificada e interpretável que combine informações extraídas automaticamente das imagens com restrições fornecidas por um modelo físico.

---

## 2. Abordagem de Pesquisa

A metodologia combina três componentes principais:

1. **Detecção dos jogadores:** utilização de modelos da família YOLO para fornecer uma referência espacial aproximada para a estimativa da escala na imagem e da altura inicial da bola.
2. **Localização e acompanhamento temporal da bola:** utilização da arquitetura TrackNet ao longo dos quadros da sequência de vídeo. As coordenadas fornecidas pela TrackNet não são utilizadas diretamente para converter a posição da bola em altura física.
3. **Reconstrução da componente vertical:** aplicação de um modelo físico de movimento sob aceleração gravitacional constante, utilizando como principais condições de contorno a altura inicial estimada ($y_0$) e o tempo total de voo ($t_{\text{voo}}$) até o primeiro contato da bola com a quadra.

---

## 3. Dados e Detecção dos Jogadores

O conjunto de dados utilizado para o treinamento do detector de jogadores foi construído a partir de vídeos de partidas de tênis. As imagens foram anotadas com caixas delimitadoras (*bounding boxes*) utilizando a ferramenta **CVAT**.

Foram consideradas duas classes:
* **`Player Up`:** jogador localizado no lado da quadra mais distante da câmera.
* **`Player Down`:** jogador localizado no lado mais próximo da câmera.

Essa classificação permite identificar especificamente os dois jogadores envolvidos na partida, desconsiderando outras pessoas eventualmente presentes na cena, como árbitros, boleiros ou espectadores.

---

## 4. Reconstrução da Altura da Bola

A pesquisa utiliza uma **câmera traseira** como entrada principal do procedimento de reconstrução:

* **Altura inicial ($y_0$):** estimada utilizando a altura conhecida do jogador e sua *bounding box* como referência aproximada de escala. Como a postura do jogador, a perspectiva da câmera e a posição relativa entre jogador e bola introduzem incertezas, essa estimativa pode ser complementada por correção manual.
* **Tempo total de voo ($t_{\text{voo}}$):** determinado a partir do intervalo entre o quadro inicial da trajetória analisada e o primeiro contato da bola com a superfície da quadra.
* **Trajetória vertical:** calculada a partir dessas condições utilizando um modelo cinemático com aceleração gravitacional constante ($g$).

---

## 5. Validação Experimental

Uma segunda câmera, posicionada **lateralmente à quadra**, é utilizada exclusivamente como referência experimental independente para avaliação da altura reconstruída.

Para estabelecer uma relação aproximada entre pixels e unidades físicas na vista lateral, podem ser utilizadas como referências:
* A altura conhecida do jogador e sua *bounding box*;
* A altura conhecida da rede;
* O contato da bola com a superfície da quadra, correspondente à altura zero ($y = 0$), quando esse evento está visível na sequência.

As sequências das câmeras traseira e lateral são alinhadas temporalmente utilizando como referência o instante de contato entre a raquete e a bola. A câmera lateral **não participa** do cálculo da trajetória reconstruída; sua função é permitir a comparação entre a altura estimada pelo método e uma referência experimental independente.

---

## 6. Modelos de Visão Computacional

### YOLO
Modelos da família YOLO são utilizados para detectar os jogadores e fornecer suas caixas delimitadoras. No trabalho preparado para publicação nas *Notas Técnicas do CBPF*, os resultados apresentados foram obtidos utilizando a arquitetura **YOLOv10n**, com *fine-tuning* para as classes `Player Up` e `Player Down`.

**Configuração de treinamento:**
* **Hardware:** 4x GPUs NVIDIA RTX A6000
* **Resolução de entrada:** $640 \times 640$ pixels
* **Batch size:** 128
* **Épocas:** limite máximo de 1000 épocas (*early stopping* com *patience* de 200)
* **Estratégia:** treinamento multiescala

### TrackNet
A **TrackNet** é utilizada com pesos pré-treinados para localizar e acompanhar temporalmente a bola. Neste estudo, a TrackNet não foi submetida a novo treinamento com as sequencias experimentais e não é utilizada para determinar diretamente a altura física da bola — sua função é apoiar a localização da bola e a delimitação temporal da trajetória analisada.

---

## 7. Conteúdo do Repositório

O repositório reúne materiais produzidos em diferentes etapas do processo de Pesquisa e Desenvolvimento:

* Scripts relacionados à preparação e divisão dos dados;
* Scripts de treinamento de modelos de detecção;
* Notebooks utilizados durante o desenvolvimento e análise da metodologia;
* Resultados e figuras produzidos durante os experimentos;
* Materiais relacionados à reconstrução e avaliação da altura da bola.

*Nota: Como o repositório registra a evolução da pesquisa, alguns arquivos correspondem a experimentos realizados em momentos diferentes do desenvolvimento.*

---

## 8. Publicação Associada

A metodologia e os resultados principais estão descritos no trabalho preparado para publicação nas **Notas Técnicas do Centro Brasileiro de Pesquisas Físicas (CBPF)**:

> *"Reconstrução da trajetória vertical de uma bola de tênis a partir de vídeo utilizando visão computacional e modelo físico"*

---

## 9. Nota sobre as Versões `YOLOv10n` e `YOLOv10s`

Os resultados apresentados no artigo associado a este repositório foram obtidos utilizando a arquitetura **YOLOv10n**.

O arquivo `1TRAIN_BOX_GPU.py` atualmente disponível no repositório utiliza:

```python
model = YOLO("yolov10s.pt")
```

Esse arquivo corresponde a um experimento posterior realizado com a arquitetura **YOLOv10s** e faz parte da evolução contínua do trabalho de Pesquisa e Desenvolvimento. Portanto, a presença de `yolov10s.pt` nesse script não indica que a YOLOv10s tenha sido utilizada para gerar os resultados apresentados na publicação associada.
