def tem_recorte(nome: str) -> bool:
    """Vídeos do URFD (nome com 'cam') trazem profundidade + RGB lado a lado."""
    return "cam" in nome


def largura_rgb(largura_total: int, nome: str) -> int:
    """Largura da imagem RGB: metade no URFD, inteira nos vídeos próprios."""
    return largura_total // 2 if tem_recorte(nome) else largura_total