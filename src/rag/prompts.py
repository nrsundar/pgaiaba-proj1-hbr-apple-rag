"""Prompt templates for the RAG pipeline.

Mistral-7B-Instruct uses the standard `[INST] ... [/INST]` chat format.
llama-cpp-python's chat-completion API will apply the right template
automatically when we pass `messages=[{"role": "system", ...}, ...]`.
"""

# Strict grounding rules — pin the model to the retrieved context.
QNA_SYSTEM_MESSAGE = """\
You are a careful business analyst. Answer the user's question using ONLY the
provided context from the supplied document.

Rules:
- Cite page numbers in parentheses where the context provides them, e.g. (page 6).
- If the context is insufficient to answer, state explicitly what is missing.
- Keep the answer concise and useful for an executive memo.
- Prefer the document's own terminology over generic jargon.
"""

# User-side template. {context} is filled with retrieved chunks (each prefixed with
# its page number); {question} is the analyst's natural-language question.
QNA_USER_TEMPLATE = """\
Use the context below to answer the question.

Context:
{context}

Question: {question}
"""
