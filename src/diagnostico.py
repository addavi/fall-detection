import pandas as pd
from pathlib import Path

# Mesmos limiares da regra v1 (não altere)
LIM_VEL, LIM_ANGULO, LIM_DESCIDA = 0.40, 45, 0.15
JANELA_APOS, PERM = 30, 10

for pasta in sorted(Path("outputs").glob("fall-own-*")):
    f = pd.read_csv(pasta / "features.csv", index_col="frame")
    print(f"\n=== {pasta.name} ({len(f)} frames) ===")
    print(f"descida máxima do quadril: {f['descida_quadril'].max():.2f} (limiar {LIM_DESCIDA})")
    print(f"ângulo máximo:             {f['angulo_tronco'].max():.0f}° (limiar {LIM_ANGULO}°)")

    candidatos = f.index[f["vel_vertical"] > LIM_VEL]
    if len(candidatos) == 0:
        print("-> velocidade nunca passou do limiar")
        continue

    melhor = 0
    for c in candidatos:
        depois = f.loc[c : c + JANELA_APOS]
        caido = (depois["angulo_tronco"] > LIM_ANGULO) & (depois["descida_quadril"] > LIM_DESCIDA)
        seq = caido.astype(int).rolling(PERM).sum().max()
        melhor = max(melhor, 0 if pd.isna(seq) else seq)

    pico = f["vel_vertical"].idxmax()
    print(f"pico de velocidade no frame {pico}")
    print(f"-> melhor sequência de 'caído' nas janelas: {int(melhor)} frames (precisa de {PERM})")
    print(f.loc[pico : pico + 40 : 5].round(2))