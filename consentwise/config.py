from __future__ import annotations
import os 
from dataclasses import dataclass 

@dataclass
class Settings:
    classifier: str = "rules"
    llm_provider : str | None = None 
    llm_model : str | None = None 
    use_nli : bool = False
    nli_model : str = os.getenv("CW_NLI_MODEL", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")
    max_clause_words : int = 90 
    llm_batch_size : int = 6 
    workers : int = 4

    def validate(self) -> None:
        if self.classifier not in {"rules", "llm", "hybrid"}:
            raise ValueError(f"classification must be rules|llm|hybrid, got {self.classifier!r}")
        if self.classifier in {"llm", "hybrid"} and not self.llm_provider:
            raise ValueError (f"classifier={self.classifier!r} needs an llm_provider")