from pathlib import Path

import torch

from .device import get_device
from .data import file_hash
from .model import create_model
from .parsing.typescript import extract_repository_functions
from .tokenization import load_tokenizer, tokenize_batch


class NeuralCodeSearch:
    def __init__(self, model, tokenizer, functions, device, batch_size=32, query_length=64, code_length=256):
        if not functions:
            raise ValueError("No functions found in the repository")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        self.model = model.to(device)
        self.model.eval()
        self.tokenizer = tokenizer
        self.functions = list(functions)
        self.device = device
        self.query_length = query_length
        self.code_length = code_length

        batches = []
        with torch.no_grad():
            for start in range(0, len(self.functions), batch_size):
                functions_batch = self.functions[start:start + batch_size]
                inputs = tokenize_batch(
                    tokenizer=self.tokenizer,
                    texts=[function["code"] for function in functions_batch],
                    max_length=self.code_length,
                    device=self.device,
                )
                vectors = self.model(inputs["input_ids"], inputs["attention_mask"])
                batches.append(vectors)

        self.code_vectors = torch.cat(batches, dim=0)

    @torch.no_grad()
    def retrieve(self, query, top_k=3):
        query = query.strip()
        if not query or top_k <= 0:
            return []

        self.model.eval()
        inputs = tokenize_batch(
            tokenizer=self.tokenizer,
            texts=[query],
            max_length=self.query_length,
            device=self.device,
        )

        query_vector = self.model(
            inputs["input_ids"],
            inputs["attention_mask"],
        )
        scores = (query_vector @ self.code_vectors.T)[0]
        indices = scores.argsort(descending=True)[:top_k].tolist()

        return [
            {**self.functions[i], "score": scores[i].item()}
            for i in indices
        ]


def load_function_search(root, functions, batch_size=32):
    root = Path(root)
    device = get_device()
    path = root / "checkpoints/best.pt"
    tokenizer_path = root / "checkpoints/tokenizer.json"
    if not path.exists() or not tokenizer_path.exists():
        raise FileNotFoundError("Run tune/scaling/ablation to export checkpoints/best.pt and tokenizer.json, or copy both files from the training machine.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("tokenizer_sha256") != file_hash(tokenizer_path):
        raise ValueError("Checkpoint/tokenizer hash mismatch")
    tokenizer = load_tokenizer(tokenizer_path)
    config = checkpoint["config"]
    model = create_model(tokenizer, config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    search = NeuralCodeSearch(model, tokenizer, functions, device, batch_size, config["query_length"], config["code_length"])
    return search, checkpoint


def load_repository_search(root, repository_path=None, batch_size=32):
    root = Path(root).resolve()
    repository_path = (
        Path(repository_path).resolve()
        if repository_path is not None
        else root / "tests/fixtures/sample_repository"
    )
    functions = extract_repository_functions(repository_path)
    search, checkpoint = load_function_search(root, functions, batch_size)
    print("Device:", search.device)
    print("Loaded epoch:", checkpoint.get("epoch"))
    print("Functions found:", len(functions))
    print("Code vectors shape:", search.code_vectors.shape)
    return search, checkpoint
