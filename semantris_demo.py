# semantris_demo.py
# Demonstração simples de associação de palavras via embeddings + similaridade por cosseno

from typing import List, Tuple
import numpy as np
from math import sqrt

# --- UTIL: similaridade cosseno ---
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    if np.all(a == 0) or np.all(b == 0):
        return 0.0
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

# --- OPÇÃO A: usar gensim e embeddings reais (requer instalação e arquivo pré-treinado)
def load_gensim_model(path_to_bin):
    """
    Exemplo:
    from gensim.models import KeyedVectors
    model = KeyedVectors.load_word2vec_format(path_to_bin, binary=True)
    """
    try:
        from gensim.models import KeyedVectors
    except ImportError:
        raise RuntimeError("Instale gensim: pip install gensim")
    model = KeyedVectors.load_word2vec_format(path_to_bin, binary=True)
    return model

def top_k_by_gensim(model, clue: str, candidates: List[str], k=5) -> List[Tuple[str, float]]:
    """
    Usa o model.wv (KeyedVectors) para calcular similaridade.
    Retorna lista de (palavra, similaridade) ordenada.
    """
    results = []
    for w in candidates:
        # proteger contra palavras fora do vocabulário
        if clue in model.key_to_index and w in model.key_to_index:
            sim = model.similarity(clue, w)
        else:
            # se algum não existir, tenta aproximar com 0
            sim = 0.0
        results.append((w, sim))
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:k]

# --- OPÇÃO B: fallback pequeno para demonstração sem modelos grandes ---
def build_simple_embeddings(vocab: List[str], seed=42) -> dict:
    """
    Cria embeddings pequenos e determinísticos (para demo). Não é semântico real — apenas
    serve para demonstrar a mecânica de similaridade.
    """
    rng = np.random.RandomState(seed)
    emb_dim = 50
    embeddings = {w: rng.normal(size=(emb_dim,)) for w in vocab}
    # opcional: normalizar
    for w in embeddings:
        embeddings[w] = embeddings[w] / np.linalg.norm(embeddings[w])
    return embeddings

def top_k_by_simple_embeddings(embeddings: dict, clue: str, candidates: List[str], k=5):
    if clue not in embeddings:
        print(f"[Aviso] pista '{clue}' não está no vocabulário. Usando vetor aleatório.")
        # cria vetor aleatório (determinístico) para pista
        rng = np.random.RandomState(sum(map(ord, clue)) % 10000)
        clue_vec = rng.normal(size=(len(next(iter(embeddings.values()))),))
        clue_vec = clue_vec / np.linalg.norm(clue_vec)
    else:
        clue_vec = embeddings[clue]

    results = []
    for w in candidates:
        if w in embeddings:
            sim = cosine_similarity(clue_vec, embeddings[w])
        else:
            sim = -1.0
        results.append((w, sim))
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:k]

# --- EXEMPLO DE USO ---
if __name__ == "__main__":
    # conjunto de palavras "em jogo" (exemplo)
    board = ["gato", "cachorro", "maçã", "carro", "avião", "felino", "bicicleta", "laranja", "computador", "peixe"]

    # Demo com embeddings toy
    emb = build_simple_embeddings(board)
    clue = "gato"
    print("Pista:", clue)
    print("Top 5 candidatos (fallback toy):")
    for w, s in top_k_by_simple_embeddings(emb, clue, board, k=5):
        print(f"  {w:12}  sim={s:.4f}")

    # Se preferir usar gensim + modelo real:
    # path = "GoogleNews-vectors-negative300.bin"
    # model = load_gensim_model(path)
    # print("Top 5 (modelo real):")
    # for w, s in top_k_by_gensim(model, clue, board, k=5):
    #     print(f"  {w:12}  sim={s:.4f}")
