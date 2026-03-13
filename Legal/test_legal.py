"""Automated tests for Legal RAG project."""
import sys
import os
from pathlib import Path
from unittest.mock import MagicMock, patch, mock_open
import pytest

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))


# ---------------------------------------------------------------------------
# utils.py tests
# ---------------------------------------------------------------------------

class TestLoadAllPdfs:
    def test_returns_empty_for_nonexistent_dir(self):
        from utils import load_all_pdfs
        result = load_all_pdfs("/nonexistent/path/12345")
        assert result == []

    def test_returns_empty_for_empty_dir(self, tmp_path):
        from utils import load_all_pdfs
        result = load_all_pdfs(tmp_path)
        assert result == []

    def test_loads_pdf_with_text(self, tmp_path):
        from utils import load_all_pdfs
        from langchain_core.documents import Document

        # Create a fake PDF file with extractable text using pypdf
        import pypdf
        from pypdf import PdfWriter
        writer = PdfWriter()
        page = writer.add_blank_page(width=200, height=200)
        pdf_path = tmp_path / "test.pdf"
        with open(pdf_path, "wb") as f:
            writer.write(f)

        # Even blank pages return empty text; mock PdfReader to return text
        with patch("utils.PdfReader") as MockReader:
            mock_page = MagicMock()
            mock_page.extract_text.return_value = "This is legal text."
            mock_instance = MagicMock()
            mock_instance.pages = [mock_page]
            MockReader.return_value = mock_instance

            docs = load_all_pdfs(tmp_path)

        assert len(docs) == 1
        assert isinstance(docs[0], Document)
        assert "legal text" in docs[0].page_content
        assert str(pdf_path) == docs[0].metadata["source"]

    def test_skips_pdf_with_no_text(self, tmp_path):
        from utils import load_all_pdfs

        pdf_path = tmp_path / "empty.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 empty")

        with patch("utils.PdfReader") as MockReader:
            mock_page = MagicMock()
            mock_page.extract_text.return_value = ""
            mock_instance = MagicMock()
            mock_instance.pages = [mock_page]
            MockReader.return_value = mock_instance

            docs = load_all_pdfs(tmp_path)

        assert docs == []

    def test_handles_corrupt_pdf_gracefully(self, tmp_path):
        from utils import load_all_pdfs

        pdf_path = tmp_path / "bad.pdf"
        pdf_path.write_bytes(b"not a pdf")

        with patch("utils.PdfReader", side_effect=Exception("corrupt")):
            docs = load_all_pdfs(tmp_path)

        assert docs == []

    def test_accepts_string_path(self, tmp_path):
        from utils import load_all_pdfs
        result = load_all_pdfs(str(tmp_path))
        assert isinstance(result, list)


class TestCreateVectorstore:
    def test_raises_on_empty_docs(self):
        from utils import create_vectorstore
        with pytest.raises(ValueError, match="No documents"):
            create_vectorstore([])

    def test_creates_vectorstore_with_docs(self, tmp_path):
        from utils import create_vectorstore
        from langchain_core.documents import Document

        docs = [Document(page_content="Legal contract clause one.", metadata={"source": "a.pdf"})]

        with patch("utils.HuggingFaceEmbeddings") as MockEmb, \
             patch("utils.FAISS") as MockFAISS:
            mock_vs = MagicMock()
            MockFAISS.from_documents.return_value = mock_vs

            vs = create_vectorstore(docs, persist_directory=str(tmp_path / "idx"))

        assert vs is mock_vs
        MockFAISS.from_documents.assert_called_once()

    def test_saves_index_to_directory(self, tmp_path):
        from utils import create_vectorstore
        from langchain_core.documents import Document

        docs = [Document(page_content="Contract terms.", metadata={"source": "b.pdf"})]
        idx_dir = tmp_path / "faiss_idx"

        with patch("utils.HuggingFaceEmbeddings"), \
             patch("utils.FAISS") as MockFAISS:
            mock_vs = MagicMock()
            MockFAISS.from_documents.return_value = mock_vs

            create_vectorstore(docs, persist_directory=str(idx_dir))

        mock_vs.save_local.assert_called_once_with(str(idx_dir))
        assert idx_dir.exists()


# ---------------------------------------------------------------------------
# chains.py tests
# ---------------------------------------------------------------------------

class TestFormatDocs:
    def test_empty_docs_returns_fallback(self):
        from chains import format_docs
        assert format_docs([]) == "No documents available"
        assert format_docs(None) == "No documents available"

    def test_formats_single_doc(self):
        from chains import format_docs
        from langchain_core.documents import Document
        docs = [Document(page_content="Article 21 of the Constitution.")]
        result = format_docs(docs)
        assert result == "Article 21 of the Constitution."

    def test_formats_multiple_docs_with_separator(self):
        from chains import format_docs
        from langchain_core.documents import Document
        docs = [
            Document(page_content="First clause."),
            Document(page_content="Second clause."),
        ]
        result = format_docs(docs)
        assert "First clause." in result
        assert "Second clause." in result
        assert "\n\n" in result


class TestBuildRagChain:
    def test_chain_question_is_string_not_dict(self):
        """Regression: question callable must extract string, not pass full dict."""
        from chains import build_rag_chain
        import inspect

        with patch("chains.ChatGoogleGenerativeAI"):
            chain = build_rag_chain(None, [], "fake-key")

        # The first step in the LCEL chain is the RunnableParallel dict
        # Its 'question' entry must return a plain string
        first_step = chain.first
        question_runnable = first_step.steps__.get("question")
        assert question_runnable is not None, "No 'question' key in chain step"
        result = question_runnable.invoke({"question": "Is this valid?"})
        assert isinstance(result, str), f"Expected str, got {type(result)}: {result!r}"
        assert result == "Is this valid?"

    def test_chain_built_without_vectorstore(self):
        from chains import build_rag_chain
        with patch("chains.ChatGoogleGenerativeAI"):
            chain = build_rag_chain(None, [], "fake-key")
        assert chain is not None

    def test_chain_built_with_case_docs(self):
        from chains import build_rag_chain
        from langchain_core.documents import Document
        case_docs = [Document(page_content="Case fact 1.")]
        with patch("chains.ChatGoogleGenerativeAI"):
            chain = build_rag_chain(None, case_docs, "fake-key")
        assert chain is not None

    def test_model_uses_gemini(self):
        """Model must be Gemini (ChatGoogleGenerativeAI), not Groq."""
        import chains
        import inspect
        src = inspect.getsource(chains.build_rag_chain)
        assert "ChatGoogleGenerativeAI" in src, "LLM must be ChatGoogleGenerativeAI"
        assert "gemini" in src, "Model name must reference gemini"

    def test_get_context_returns_string(self):
        """get_context must return a string, not a dict."""
        from chains import build_rag_chain
        from langchain_core.documents import Document

        mock_vs = MagicMock()
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = [Document(page_content="Ref doc content.")]
        mock_vs.as_retriever.return_value = mock_retriever

        with patch("chains.ChatGoogleGenerativeAI"):
            chain = build_rag_chain(mock_vs, [], "fake-key")

        context_runnable = chain.first.steps__.get("context")
        assert context_runnable is not None
        result = context_runnable.invoke({"question": "What is Article 21?"})
        assert isinstance(result, str), f"context must be str, got {type(result)}"
        assert "Ref doc content." in result

    def test_question_value_is_string_in_chain(self):
        """Regression: question passed to prompt must be a plain string, not a dict."""
        from chains import build_rag_chain

        with patch("chains.ChatGoogleGenerativeAI"):
            chain = build_rag_chain(None, [], "fake-key")

        question_runnable = chain.first.steps__.get("question")
        assert question_runnable is not None
        result = question_runnable.invoke({"question": "Is this a valid test?"})
        assert isinstance(result, str), (
            f"question must be a plain string, got {type(result)}: {result!r}"
        )
        assert result == "Is this a valid test?"


# ---------------------------------------------------------------------------
# app.py path configuration tests
# ---------------------------------------------------------------------------

class TestAppPaths:
    def test_case_root_is_inside_project(self):
        """CASE_ROOT must resolve inside the project directory, not ~/LegalRAG."""
        # Read source directly to check path logic without running streamlit
        app_src = Path(__file__).parent / "app.py"
        src = app_src.read_text(encoding="utf-8")

        assert "LegalRAG" not in src, (
            "CASE_ROOT/SAMPLE_ROOT must not reference '~/LegalRAG' — "
            "use the project directory (Path(__file__).parent) instead"
        )

    def test_sample_root_is_inside_project(self):
        app_src = Path(__file__).parent / "app.py"
        src = app_src.read_text(encoding="utf-8")
        assert "Path.home()" not in src or "LegalRAG" not in src, (
            "SAMPLE_ROOT must not point to home directory"
        )

    def test_use_case_respected_in_chain_build(self):
        """When use_case=False, case_docs must be empty list, not all docs."""
        app_src = Path(__file__).parent / "app.py"
        src = app_src.read_text(encoding="utf-8")
        # After fix, the chain call must respect use_case — check the pattern
        assert "case_docs if use_case" in src or "[] if not use_case" in src or \
               "use_case else []" in src, (
            "build_rag_chain call must respect use_case checkbox: pass [] when use_case=False"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
