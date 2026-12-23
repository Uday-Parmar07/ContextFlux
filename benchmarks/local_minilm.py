"""Optional offline MiniLM worker for synthetic benchmarks in a separate Python runtime."""

import json
import os
import sys


def main() -> None:
    # Transformers can run BERT without optional scientific classifiers or scipy.
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    sys.modules["sklearn"] = None
    sys.modules["scipy"] = None
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(1)
    path = sys.argv[1]
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = (
        AutoModel.from_pretrained(path, local_files_only=True, use_safetensors=True).cpu().eval()
    )
    print(
        json.dumps([sys.version.split()[0], torch.__version__, transformers.__version__]),
        flush=True,
    )
    with torch.inference_mode():
        for line in sys.stdin:
            texts = json.loads(line)
            batch = tokenizer(
                texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
            )
            states = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            pooled = (states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            print(json.dumps(pooled.tolist()), flush=True)


if __name__ == "__main__":
    main()
