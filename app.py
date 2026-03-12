from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

from src.config import Settings
from src.document_loader import PolicyDocumentLoader
from src.llm_client import HFLLMClient
from src.rag_chain import HRPolicyRAG
from src.synthetic_data import save_synthetic_data
from src.utils import setup_logging
from src.vector_store import PolicyVectorStore


def _run_async(coro: Any) -> Any:
    return asyncio.run(coro)


def _vector_index_exists(path: Path) -> bool:
    return (path / "index.faiss").exists() and (path / "index.pkl").exists()


def _initialize_system(settings: Settings, rebuild_index: bool = False) -> Dict[str, Any]:
    logger = setup_logging(settings.log_file_path)
    logger.info("Initializing HR Policy Assistant")

    save_synthetic_data(
        policy_path=str(settings.policy_data_path),
        hris_path=str(settings.hris_data_path),
        force=False,
        policy_count=settings.synthetic_policy_count,
        employee_count=settings.synthetic_employee_count,
        seed=settings.synthetic_seed,
    )

    loader = PolicyDocumentLoader(
        policy_path=str(settings.policy_data_path), hris_path=str(settings.hris_data_path)
    )
    policy_docs = loader.load_policy_documents()
    employee_docs = loader.load_employee_documents()

    vector_store_dir = settings.vector_store_dir
    vector = None
    if rebuild_index or not _vector_index_exists(vector_store_dir):
        logger.info("Building FAISS index from policy documents")
        vector = PolicyVectorStore(settings.embedding_model_name)
        vector.create_vector_store(policy_docs)
        vector.save_local(str(vector_store_dir))
    else:
        try:
            vector = PolicyVectorStore.load_local(
                str(vector_store_dir), settings.embedding_model_name
            )
        except Exception as exc:
            logger.warning("Failed to load existing vector store, rebuilding: %s", exc)
            vector = PolicyVectorStore(settings.embedding_model_name)
            vector.create_vector_store(policy_docs)
            vector.save_local(str(vector_store_dir))

    llm_client = HFLLMClient(
        model_id=settings.hf_model_id,
        api_token=settings.hf_api_token,
        provider=settings.hf_provider,
        max_tokens=settings.llm_max_tokens,
        temperature=settings.llm_temperature,
        timeout_seconds=settings.llm_timeout_seconds,
        use_local_model=settings.use_local_hf_model,
    )

    rag = HRPolicyRAG(
        vector_store=vector,
        llm_client=llm_client,
        hris_data_path=str(settings.hris_data_path),
        demo_mode=settings.demo_mode,
        authenticated_employee_id=settings.authenticated_employee_id or None,
    )

    return {
        "logger": logger,
        "loader": loader,
        "vector": vector,
        "rag": rag,
        "policy_doc_count": len(policy_docs),
        "employee_doc_count": len(employee_docs),
    }


def _render_sources(sources: List[Dict[str, Any]]) -> None:
    if not sources:
        st.info("No supporting documents were retrieved.")
        return
    st.subheader("Retrieved Documents")
    for idx, source in enumerate(sources, start=1):
        metadata = source.get("metadata", {})
        title = metadata.get("title") or metadata.get("name") or f"Document {idx}"
        subtitle = metadata.get("category") or metadata.get("employment_status") or "N/A"
        with st.expander(f"{idx}. {title} ({subtitle})"):
            st.text(source.get("content", ""))
            st.json(metadata)


def main() -> None:
    st.set_page_config(page_title="HR Policy Assistant", layout="wide")
    st.title("AI-Powered HR Policy Assistant")
    st.caption(
        "RAG over HR policies with secure employee-specific HRIS lookup and Hugging Face LLM generation."
    )

    settings = Settings.from_env()

    with st.sidebar:
        st.header("Controls")
        debug_mode = st.toggle("Debug mode", value=False)
        rebuild_requested = st.button("Rebuild Vector Store")
        st.write(f"Demo mode: `{settings.demo_mode}`")
        st.write(f"HF model: `{settings.hf_model_id}`")

    if rebuild_requested or "system" not in st.session_state:
        with st.spinner("Initializing system..."):
            st.session_state["system"] = _initialize_system(
                settings=settings, rebuild_index=rebuild_requested
            )

    system = st.session_state["system"]
    rag: HRPolicyRAG = system["rag"]

    st.success(
        f"System ready. Policies indexed: {system['policy_doc_count']} | HRIS records loaded: {system['employee_doc_count']}"
    )

    st.subheader("Sample Questions")
    st.markdown(
        "\n".join(
            [
                "- What is our remote work policy?",
                "- How many PTO days do I have left?",
                "- What is the parental leave policy?",
                "- Am I eligible for sabbatical leave?",
                "- What benefits are available for dental and vision?",
                "- How many sick leave days does employee E80907 have? (demo mode)",
            ]
        )
    )

    employee_id: Optional[str] = None
    if settings.demo_mode and rag.hris_index:
        employee_options = [""] + sorted(rag.hris_index.keys())
        employee_id = st.selectbox(
            "Select employee (optional, demo mode)", options=employee_options, index=0
        )
        employee_id = employee_id or None
    elif not settings.demo_mode:
        st.info(
            "Secure mode is enabled. Only authenticated employee access is allowed for personal data."
        )

    question = st.text_input("Ask an HR question", placeholder="Enter your question here")
    submit = st.button("Submit")

    if submit:
        if not question.strip():
            st.error("Please enter a question.")
            return

        with st.spinner("Processing query..."):
            result = _run_async(rag.query(question=question.strip(), employee_id=employee_id))

        if debug_mode:
            st.subheader("Debug Payload")
            st.json(result)

        if "error" in result:
            st.error(result["error"])
        else:
            st.subheader("Answer")
            st.write(result.get("answer", "No answer generated."))

        _render_sources(result.get("sources", []))


if __name__ == "__main__":
    main()
