import pandas as pd
from pathlib import Path

LIM_VEL, LIM_ANGULO, LIM_DESCIDA = 0.40, 45, 0.15

# Vídeos já vistos durante o desenvolvimento
DEV = {f"fall-0{i}-cam0" for i in range(1, 6)} | {f"adl-0{i}-cam0" for i in range(1, 6)}


def detectar(feats, janela, perm, consecutivo):
    for f in feats.index[feats["vel_vertical"] > LIM_VEL]:
        depois = feats.loc[f : f + janela]
        caido = ((depois["angulo_tronco"] > LIM_ANGULO)
                 & (depois["descida_quadril"] > LIM_DESCIDA)).astype(int)
        if consecutivo:
            ok = caido.rolling(perm).sum().max() >= perm
        else:
            ok = caido.sum() >= perm
        if ok:
            return True
    return False


linhas = []
for pasta in sorted(Path("outputs").iterdir()):
    arq = pasta / "features.csv"
    if not arq.exists():
        continue
    feats = pd.read_csv(arq, index_col="frame")
    nome = pasta.name
    linhas.append({
        "video": nome,
        "real": nome.startswith("fall"),
        "grupo": "desenvolvimento" if (nome in DEV or "own" in nome) else "validação",
        "v1": detectar(feats, 30, 10, True),
        "v2": detectar(feats, 90, 10, False),
    })

t = pd.DataFrame(linhas)
print(t.to_string(index=False))

for grupo, g in t.groupby("grupo"):
    for v in ["v1", "v2"]:
        vp = (g["real"] & g[v]).sum()
        fn = (g["real"] & ~g[v]).sum()
        fp = (~g["real"] & g[v]).sum()
        vn = (~g["real"] & ~g[v]).sum()
        rec = f"{vp/(vp+fn):.2f}" if vp + fn else "n/a"
        pre = f"{vp/(vp+fp):.2f}" if vp + fp else "n/a"
        print(f"[{grupo}] {v}: VP={vp} FN={fn} FP={fp} VN={vn} | recall={rec} precisão={pre}")

Path("docs").mkdir(exist_ok=True)
t.to_csv("docs/comparacao_v1_v2.csv", index=False)