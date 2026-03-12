from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Optional

from huggingface_hub import InferenceClient

from .utils import setup_logging

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
except ImportError:
    AutoModelForCausalLM = None
    AutoTokenizer = None
    pipeline = None


class HFLLMClient:
    def __init__(
        self,
        model_id: str,
        api_token: str,
        provider: str = "hf-inference",
        max_tokens: int = 350,
        temperature: float = 0.2,
        timeout_seconds: int = 40,
        use_local_model: bool = False,
    ) -> None:
        self.logger = setup_logging(Path("logs/hr_assistant.log"))
        self.model_id = model_id
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self.use_local_model = use_local_model
        self.api_token = api_token
        self.provider = provider
        self.is_endpoint_url = model_id.startswith("https://") or model_id.startswith(
            "http://"
        )
        self._inference_client: Optional[InferenceClient] = None
        self._local_pipeline = None
        self._initialize_client()

    def _initialize_client(self) -> None:
        if self.use_local_model:
            if AutoTokenizer is None or AutoModelForCausalLM is None or pipeline is None:
                raise RuntimeError(
                    "transformers is required for local model mode but is not available"
                )
            self.logger.info("Initializing local HF model: %s", self.model_id)
            tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            model = AutoModelForCausalLM.from_pretrained(self.model_id)
            self._local_pipeline = pipeline(
                "text-generation", model=model, tokenizer=tokenizer
            )
            return

        if self.is_endpoint_url:
            self.logger.info("Initializing HF Inference client for endpoint URL")
            self._inference_client = InferenceClient(
                base_url=self.model_id,
                token=self.api_token or None,
                timeout=self.timeout_seconds,
            )
            return

        self.logger.info(
            "Initializing HF Inference client for model: %s (provider=%s)",
            self.model_id,
            self.provider,
        )
        self._inference_client = InferenceClient(
            model=self.model_id,
            provider=self.provider or "hf-inference",
            token=self.api_token or None,
            timeout=self.timeout_seconds,
        )

    def _generate_local(self, prompt: str) -> str:
        outputs = self._local_pipeline(
            prompt,
            max_new_tokens=self.max_tokens,
            temperature=self.temperature,
            do_sample=True if self.temperature > 0 else False,
        )
        if not outputs:
            return ""
        generated = outputs[0].get("generated_text", "")
        if generated.startswith(prompt):
            generated = generated[len(prompt) :]
        return generated.strip()

    def _generate_remote(self, prompt: str) -> str:
        if self._inference_client is None:
            raise RuntimeError("Inference client is not initialized")
        try:
            output = self._inference_client.text_generation(
                prompt,
                max_new_tokens=self.max_tokens,
                temperature=self.temperature,
                return_full_text=False,
            )
        except StopIteration as exc:
            raise RuntimeError(
                "No Hugging Face inference provider could serve this model. "
                f"Model: {self.model_id}. "
                "If this is a copied repo, use a provider-deployed model ID, "
                "or create a dedicated Inference Endpoint and set HF_MODEL_ID to its URL."
            ) from exc
        except Exception as exc:
            # Some providers (for example nscale) expose conversational APIs but not
            # text-generation. Fallback to chat completion when available.
            if "Task 'text-generation' not supported" in str(exc):
                return self._generate_remote_chat(prompt)
            raise
        return (output or "").strip()

    @staticmethod
    def _extract_chat_text(chat_output: Any) -> str:
        if chat_output is None:
            return ""
        choices = getattr(chat_output, "choices", None)
        if not choices:
            return str(chat_output).strip()
        first = choices[0]
        message = getattr(first, "message", None)
        if message is None:
            return str(first).strip()
        content = getattr(message, "content", "")
        if isinstance(content, str):
            return content.strip()
        return str(content).strip()

    def _generate_remote_chat(self, prompt: str) -> str:
        if self._inference_client is None:
            raise RuntimeError("Inference client is not initialized")
        self.logger.info(
            "Falling back to chat_completion for provider compatibility (provider=%s)",
            self.provider,
        )
        output = self._inference_client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        return self._extract_chat_text(output)

    def generate(self, prompt: str) -> str:
        try:
            if self.use_local_model:
                return self._generate_local(prompt)
            return self._generate_remote(prompt)
        except Exception as exc:
            self.logger.exception("HF generation failed: %s", exc)
            raise RuntimeError(f"HF generation failed: {exc}") from exc

    async def agenerate(self, prompt: str) -> str:
        return await asyncio.to_thread(self.generate, prompt)
