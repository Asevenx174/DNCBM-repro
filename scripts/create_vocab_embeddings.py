from pathlib import Path

import clip
import torch


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    vocab_path = Path("vocab/clipdissect_20k.txt")
    output_path = Path(
        "vocab/embeddings_clip_RN50_clipdissect_20k.pth"
    )

    if not vocab_path.exists():
        raise FileNotFoundError(
            f"Vocabulary file not found: {vocab_path}"
        )

    words = [
        line.strip()
        for line in vocab_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    model, _ = clip.load("RN50", device=device)
    model.eval()

    all_embeddings = []
    batch_size = 256

    with torch.no_grad():
        for start in range(0, len(words), batch_size):
            batch_words = words[start:start + batch_size]

            tokens = clip.tokenize(
                batch_words,
                truncate=True,
            ).to(device)

            embeddings = model.encode_text(tokens).float()
            embeddings = embeddings / embeddings.norm(
                dim=-1,
                keepdim=True,
            )

            all_embeddings.append(embeddings.cpu())

    all_embeddings = torch.cat(all_embeddings, dim=0)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(all_embeddings, output_path)

    print("Vocabulary words:", len(words))
    print("Embedding shape:", tuple(all_embeddings.shape))
    print("Saved to:", output_path)


if __name__ == "__main__":
    main()

