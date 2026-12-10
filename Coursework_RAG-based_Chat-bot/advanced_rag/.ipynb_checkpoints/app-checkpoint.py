"""Standalone Gradio launcher."""

from base64 import b64encode
from pathlib import Path

from src import config as cfg
from src.generator import rag_answer
from src.memory import new_session
from src.validator import validate_citations


APP_TITLE = "CORD-19 Biomedical RAG Assistant"
APP_CSS = """
.gradio-container {
    background: #ffffff;
}
#app-header h1 {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 0.75rem;
    margin: 0;
    padding: 1rem 0 0.25rem;
    color: #111827;
    font-size: clamp(1.25rem, 3vw, 2rem);
    line-height: 1.25;
    text-align: center;
}
#app-header img {
    width: 3.5rem;
    height: 3.5rem;
    flex-shrink: 0;
    object-fit: contain;
}
@media (max-width: 640px) {
    #app-header h1 { gap: 0.4rem; }
    #app-header img { width: 2.5rem; height: 2.5rem; }
}
"""


def build_theme():
    import gradio as gr

    theme = gr.themes.Default().set(
        body_background_fill="#ffffff",
        background_fill_primary="#ffffff",
    )
    # Preserve the white appearance and readable controls in browser dark mode.
    values = theme.to_dict()["theme"]
    return theme.set(**{
        name: values[name.removesuffix("_dark")]
        for name in values
        if name.endswith("_dark") and name.removesuffix("_dark") in values
    })


def chat_fn(
    message,
    history,
    mode,
    use_rerank,
    use_memory,
    session_id,
):
    result = rag_answer(
        message,
        session_id=session_id if use_memory else None,
        use_memory=use_memory,
        rewrite=use_memory,
        mode=mode,
        rerank=use_rerank,
    )

    report = validate_citations(
        result["answer"],
        result["sources"],
        abstain_text=cfg.ABSTAIN,
    )
    print(
        f"\nCitation structure valid: {report['valid']}\n"
        f"Empty answer: {report['empty_answer']}\n"
        f"Abstained: {report['abstained']}\n"
        f"Cited source IDs: {report['cited_sources']}\n"
        f"Unused source IDs: {report['unused_sources']}\n"
        f"Invalid citations: {report['invalid_citations']}\n"
        f"Uncited lines: {report['uncited_lines']}\n"
        "\n--- Available References ---\n"
        f"{report['references_block'] or '(No sources)'}",
        flush=True,
    )

    references = "\n".join(
        f"- **{source['citation']}** "
        f"`{source['doc_id']}` — {source['title']}"
        + (
            f" — [DOI]({source['url']})"
            if source["url"]
            else ""
        )
        for source in result["sources"].to_dict(
            orient="records"
        )
    )

    reply = result["answer"]
    if references:
        reply += "\n\n**Sources:**\n" + references

    return reply


def build_app():
    import gradio as gr

    symbol_path = Path(__file__).resolve().parent / "data/images/covid-19-symbol.svg"
    symbol_uri = "data:image/svg+xml;base64," + b64encode(
        symbol_path.read_bytes()
    ).decode("ascii")
    symbol = f'<img src="{symbol_uri}" alt="" aria-hidden="true">'

    with gr.Blocks(title=APP_TITLE) as demo:
        gr.HTML(
            f"<h1>{symbol}<span>{APP_TITLE}</span>{symbol}</h1>",
            elem_id="app-header",
        )
        gr.Markdown(
            "Ask questions about COVID-19 literature "
            "with inline citations to retrieved abstracts."
        )
        session_state = gr.State(value=new_session)

        with gr.Row(equal_height=False, elem_id="chat-layout"):
            chat_column = gr.Column(scale=3, min_width=360, elem_id="chat-panel")

            with gr.Column(scale=1, min_width=280, elem_id="settings-panel"):
                with gr.Accordion("Additional Inputs", open=True):
                    mode_input = gr.Radio(
                        ["hybrid", "dense", "bm25"],
                        value="hybrid",
                        label="Retrieval Mode",
                    )

                    rerank_input = gr.Checkbox(
                        value=True,
                        label="Enable Cross-Encoder Reranker",
                    )

                    memory_input = gr.Checkbox(
                        value=True,
                        label="Enable Conversational Chat",
                        info=(
                            "Checked: use conversation history. "
                            "Unchecked: answer each question independently. "
                            "Switching modes starts a fresh conversation."
                        ),
                    )

            # Render the controls first so ChatInterface uses this side panel.
            with chat_column:
                chatbot = gr.Chatbot(height=600, render=False)
                gr.ChatInterface(
                    fn=chat_fn,
                    chatbot=chatbot,
                    additional_inputs=[
                        mode_input,
                        rerank_input,
                        memory_input,
                        session_state,
                    ],
                )

        memory_input.input(
            fn=new_session,
            outputs=[session_state],
            queue=False,
        )
        chatbot.clear(
            fn=new_session,
            outputs=[session_state],
            queue=False,
        )

    return demo


def main():
    from src.llm import check_ollama_model
    from src.retriever import get_es

    cfg.validate_generation_settings()

    if not get_es().indices.exists(index=cfg.INDEX):
        raise RuntimeError(
            f"Prepare the Elasticsearch index first: {cfg.INDEX}"
        )

    check_ollama_model()

    build_app().launch(
        theme=build_theme(),
        css=APP_CSS,
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
    )


if __name__ == "__main__":
    main()
