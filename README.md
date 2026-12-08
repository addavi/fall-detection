# Detecção de Quedas com YOLO11-Pose

Projeto de visão computacional que detecta quedas de pessoas usando
estimativa de pose (YOLO11-Pose) e uma regra baseada em keypoints.
Trabalho acadêmico em andamento.

## Demonstração

**Queda detectada (fall-08)**
![fall-08](docs/gifs/fall-08-cam0.gif)

**Deitar na cama, sem alarme na v1 (adl-10)**
![adl-10](docs/gifs/adl-10-cam0.gif)

**Vídeo próprio (fall-own-01)**
![fall-own-01](docs/gifs/fall-own-01.gif)

## Status
- [x] Etapa 1: Ambiente e repositório
- [x] Etapa 2: Dataset (URFD, 5 quedas + 5 ADL)
- [x] Etapa 3: Extração de keypoints
- [x] Etapa 4: Tratamento dos dados
- [x] Etapa 5: Features (ângulo do tronco, descida e velocidade do quadril)
- [x] Etapa 6: Regra de decisão
- [x] Etapa 7: Métricas completas e vídeos extras de ADL
- [x] Validação com vídeos próprios e vídeos novos do URFD
- [x] Comparação v1 x v2


## Resultados (26 vídeos)
| Grupo | Versão | Recall | Precisão |
|---|---|---|---|
| Desenvolvimento | v1 | 0,30 | 1,00 |
| Desenvolvimento | v2 | 0,60 | 1,00 |
| Validação (URFD, vídeos novos) | v1 | 0,86 | 1,00 |
| Validação (URFD, vídeos novos) | v2 | 0,86 | 0,75 |

A v1 é a versão adotada. A v2 gerou alarmes falsos em ADL de deitar na cama.
Limitações: amostra pequena, regra sensível ao ponto de vista da câmera,
poucas ADL de deitar, nenhuma ADL própria.

## Pipeline
1. `src/extract_keypoints.py`: roda o YOLO11-Pose e salva os keypoints
2. `src/process_keypoints.py`: filtro de confiança, interpolação, suavização e normalização
3. `src/features.py`: calcula as features
4. `src/detect_fall.py`: aplica a regra e gera as métricas

## Dataset
Dataset: UR Fall Detection Dataset (Kwolek e Kepski, Universidade de Rzeszów). Vídeos de esqueleto gerados a partir dele.
UR Fall Detection Dataset (URFD), câmera 0. Vídeos não incluídos no
repositório, apenas resultados; baixe no site oficial e coloque em `data/raw/`.

## Como rodar
​```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/extract_keypoints.py
python src/process_keypoints.py
python src/features.py
python src/detect_fall.py
python src/avaliar_v1_v2.py
​```

## Resultados preliminares (10 vídeos)
VP=3, FN=2, FP=0, VN=5 | Recall 0,60 | Precisão 1,00

Limitações: amostra pequena, limiares ajustados nos mesmos dados,
ADL sem "deitar no chão".
## Vídeos com esqueleto (YOLO11-Pose)
- [adl-01-cam0](docs/videos/adl-01-cam0.mp4)
- [adl-02-cam0](docs/videos/adl-02-cam0.mp4)
- [adl-03-cam0](docs/videos/adl-03-cam0.mp4)
- [adl-04-cam0](docs/videos/adl-04-cam0.mp4)
- [adl-05-cam0](docs/videos/adl-05-cam0.mp4)
- [adl-08-cam0](docs/videos/adl-08-cam0.mp4)
- [adl-09-cam0](docs/videos/adl-09-cam0.mp4)
- [adl-10-cam0](docs/videos/adl-10-cam0.mp4)
- [adl-11-cam0](docs/videos/adl-11-cam0.mp4)
- [fall-01-cam0](docs/videos/fall-01-cam0.mp4)
- [fall-02-cam0](docs/videos/fall-02-cam0.mp4)
- [fall-03-cam0](docs/videos/fall-03-cam0.mp4)
- [fall-04-cam0](docs/videos/fall-04-cam0.mp4)
- [fall-05-cam0](docs/videos/fall-05-cam0.mp4)
- [fall-06-cam0](docs/videos/fall-06-cam0.mp4)
- [fall-07-cam0](docs/videos/fall-07-cam0.mp4)
- [fall-08-cam0](docs/videos/fall-08-cam0.mp4)
- [fall-09-cam0](docs/videos/fall-09-cam0.mp4)
- [fall-10-cam0](docs/videos/fall-10-cam0.mp4)
- [fall-11-cam0](docs/videos/fall-11-cam0.mp4)
- [fall-12-cam0](docs/videos/fall-12-cam0.mp4)
- [fall-own-01](docs/videos/fall-own-01.mp4)
- [fall-own-02](docs/videos/fall-own-02.mp4)
- [fall-own-03](docs/videos/fall-own-03.mp4)
- [fall-own-04](docs/videos/fall-own-04.mp4)
- [fall-own-05](docs/videos/fall-own-05.mp4)
