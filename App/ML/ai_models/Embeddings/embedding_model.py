"""
Local embedding model (default: intfloat/e5-small).

Performance features (all measurable with scripts/benchmark_embeddings.py):

* **int8 dynamic quantization** (``embedding_quantization`` flag, CPU only) —
  Linear layers run in int8. Typically a clear CPU latency win for a small
  cosine-similarity cost; ALWAYS compare on your own data with the benchmark
  script before enabling, and rebuild the index (Jobs.rebuild_embeddings) if you
  want stored passages and live queries produced by the same numeric path.
* **Length-sorted micro-batching** — texts are sorted by length and processed in
  chunks of EMBEDDING_BATCH_SIZE so padding is minimal and memory is bounded
  (the sync job embeds hundreds of long product texts at once).
* ``torch.inference_mode()`` and a configurable thread count (TORCH_NUM_THREADS).
"""
from typing import List, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from App.config.base import BaseConfig
from App.config.feature_flags import FeatureFlags
from App.ML.ai_models.Embeddings.BaseEmbeddingModel import BaseEmbeddingModel
from App.observability.logger import get_logger
from App.observability.metrics import track_inference

logger = get_logger(__name__)


def average_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Mean pooling with the attention mask applied."""
    masked = last_hidden_states.masked_fill(~attention_mask[..., None].bool(), 0.0)
    return masked.sum(dim=1) / attention_mask.sum(dim=1)[..., None]


class HuggingFaceEmbeddingService(BaseEmbeddingModel):
    def __init__(
        self,
        device: Optional[str] = None,
        model_name: Optional[str] = None,
        revision: Optional[str] = None,
        quantize: Optional[bool] = None,
        batch_size: Optional[int] = None,
    ):
        self.model_name = model_name or BaseConfig.EMBEDDING_MODEL_NAME
        self.revision = revision or BaseConfig.EMBEDDING_MODEL_REVISION
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = max(1, batch_size or BaseConfig.EMBEDDING_BATCH_SIZE)

        if BaseConfig.TORCH_NUM_THREADS > 0:
            torch.set_num_threads(BaseConfig.TORCH_NUM_THREADS)

        logger.info("Loading embedding model %s@%s on %s...", self.model_name, self.revision, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, revision=self.revision)
        self.model = AutoModel.from_pretrained(self.model_name, revision=self.revision).to(self.device)
        self.model.eval()

        if quantize is None:
            quantize = FeatureFlags.is_enabled("embedding_quantization")
        self.quantized = False
        if quantize:
            if self.device == "cpu":
                self.model = torch.ao.quantization.quantize_dynamic(
                    self.model, {torch.nn.Linear}, dtype=torch.qint8
                )
                self.quantized = True
                logger.info("Embedding model quantized to int8 (dynamic)")
            else:
                logger.warning("embedding_quantization ignored: only supported on CPU")

        self._dim = self.model.config.hidden_size
        logger.info("%s ready: dim=%d quantized=%s batch=%d",
                    self.model_name, self._dim, self.quantized, self.batch_size)

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: Union[str, List[str]], prefix: str = "passage") -> np.ndarray:
        """E5 models REQUIRE the 'query: ' / 'passage: ' prefix."""
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)

        formatted = [f"{prefix}: {t}" for t in texts]
        # Sort by length so each batch pads to a similar size; restore order after.
        order = sorted(range(len(formatted)), key=lambda i: len(formatted[i]))
        out = np.empty((len(formatted), self._dim), dtype=np.float32)

        with track_inference("embedding"), torch.inference_mode():
            for start in range(0, len(order), self.batch_size):
                idx = order[start:start + self.batch_size]
                batch = self.tokenizer(
                    [formatted[i] for i in idx],
                    max_length=512, padding=True, truncation=True, return_tensors="pt",
                ).to(self.device)
                hidden = self.model(**batch).last_hidden_state
                emb = F.normalize(average_pool(hidden, batch["attention_mask"]), p=2, dim=1)
                out[idx] = emb.cpu().numpy().astype(np.float32)
        return out
