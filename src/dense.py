"""Dense retrieval: encode products and queries with a sentence-embedding model, search by cosine similarity on the GPU.

Embeddings are cached under outputs/embeddings/<model>/ so each text is encoded once.
"""

from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer

from src.data import product_text, query_text

EMB_DIR = Path(__file__).resolve().parent.parent / "outputs" / "embeddings"


def load_model(name: str, max_seq_length: int, device: str) -> SentenceTransformer:
    model = SentenceTransformer(name, device=device)
    model.max_seq_length = max_seq_length
    if device == "cuda":
        model.half()  # fp16 inference: about 2x faster, same ranking quality
    return model


def encode(model: SentenceTransformer, texts: list[str], prefix: str, batch_size: int) -> torch.Tensor:
    """L2-normalised fp16 embeddings on the CPU, one row per text."""
    emb = model.encode([prefix + t for t in texts], batch_size=batch_size, convert_to_tensor=True,
                       normalize_embeddings=True, show_progress_bar=True)
    return emb.half().cpu()


def cached(path: Path, compute) -> torch.Tensor:
    if path.exists():
        return torch.load(path)
    emb = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(emb, path)
    return emb


def catalog_embeddings(model, catalog: list[dict], cache_dir: Path, prefix: str, batch_size: int) -> torch.Tensor:
    return cached(cache_dir / "catalog.pt",
                  lambda: encode(model, [product_text(it) for it in catalog], prefix, batch_size))


def query_embeddings(model, queries: list[dict], mode: str, cache_path: Path, prefix: str,
                     batch_size: int) -> torch.Tensor:
    """mode 'join': the five reviews joined into one text. mode 'mean': each review encoded alone, then averaged."""
    def compute():
        if mode == "join":
            return encode(model, [query_text(q) for q in queries], prefix, batch_size)
        texts, owner = [], []
        for i, q in enumerate(queries):
            for r in q["reviews"]:
                texts.append(r.get("text") or "")
                owner.append(i)
        per_review = encode(model, texts, prefix, batch_size).float()
        sums = torch.zeros(len(queries), per_review.shape[1]).index_add_(0, torch.tensor(owner), per_review)
        return torch.nn.functional.normalize(sums, dim=1).half()
    return cached(cache_path, compute)


def dense_search(q_emb: torch.Tensor, d_emb: torch.Tensor, item_ids: list[str], k: int, device: str,
                 batch_size: int = 2048, return_scores: bool = False):
    """Top-k item_ids per query by cosine similarity (embeddings are already normalised).

    With `return_scores`, also returns a (num_queries, k) float tensor of the matching cosine similarities.
    """
    dtype = torch.float16 if device == "cuda" else torch.float32
    docs = d_emb.to(device, dtype)
    ranked, scores = [], []
    for start in range(0, len(q_emb), batch_size):
        q = q_emb[start:start + batch_size].to(device, dtype)
        top = (q @ docs.T).float().topk(k, dim=1)
        ranked += [[item_ids[j] for j in row] for row in top.indices.cpu().tolist()]
        scores.append(top.values.cpu())
    return (ranked, torch.cat(scores)) if return_scores else ranked
