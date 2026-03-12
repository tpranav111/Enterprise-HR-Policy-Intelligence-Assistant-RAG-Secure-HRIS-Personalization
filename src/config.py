from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    hf_model_id: str
    hf_api_token: str
    hf_provider: str
    embedding_model_name: str
    vector_store_dir: Path
    policy_data_path: Path
    hris_data_path: Path
    log_file_path: Path
    demo_mode: bool
    authenticated_employee_id: str
    llm_temperature: float
    llm_max_tokens: int
    llm_timeout_seconds: int
    use_local_hf_model: bool
    synthetic_policy_count: int
    synthetic_employee_count: int
    synthetic_seed: int

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        return cls(
            hf_model_id=os.getenv(
                "HF_MODEL_ID", "tpranav/EmpPolRAG_Qwen4-4B-Instruct"
            ),
            hf_api_token=os.getenv("HF_API_TOKEN", ""),
            hf_provider=os.getenv("HF_PROVIDER", "hf-inference"),
            embedding_model_name=os.getenv(
                "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
            ),
            vector_store_dir=Path(os.getenv("VECTOR_STORE_DIR", "vector_store/faiss_index")),
            policy_data_path=Path(os.getenv("POLICY_DATA_PATH", "data/policies.json")),
            hris_data_path=Path(os.getenv("HRIS_DATA_PATH", "data/hris_api.json")),
            log_file_path=Path(os.getenv("LOG_FILE_PATH", "logs/hr_assistant.log")),
            demo_mode=os.getenv("DEMO_MODE", "true").strip().lower() == "true",
            authenticated_employee_id=os.getenv("AUTHENTICATED_EMPLOYEE_ID", "").strip(),
            llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.2")),
            llm_max_tokens=int(os.getenv("LLM_MAX_TOKENS", "350")),
            llm_timeout_seconds=int(os.getenv("LLM_TIMEOUT_SECONDS", "40")),
            use_local_hf_model=os.getenv("USE_LOCAL_HF_MODEL", "false").strip().lower()
            == "true",
            synthetic_policy_count=int(os.getenv("SYNTHETIC_POLICY_COUNT", "120")),
            synthetic_employee_count=int(os.getenv("SYNTHETIC_EMPLOYEE_COUNT", "220")),
            synthetic_seed=int(os.getenv("SYNTHETIC_SEED", "42")),
        )
