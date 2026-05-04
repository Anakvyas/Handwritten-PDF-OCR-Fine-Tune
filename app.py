import tempfile
from typing import List, Sequence, Tuple

import gradio as gr

from finetune import (
    SAMPLE_TEXTS,
    build_model_dropdown_choices,
    default_model_choice,
    iter_finetune_events,
    resolve_model_source,
    summarize_uploaded_samples,
)
from ocr import transcribe_pdf_pages
from vision import resolve_google_vision_credentials


def transcribe_pdf(
    pdf_file,
    engine: str,
    trocr_model_choice: str,
    vision_json_path: str,
) -> Tuple[str, List[List[str]], str, str]:
    if pdf_file is None:
        raise gr.Error("Please upload a PDF file.")

    pdf_path = getattr(pdf_file, "name", pdf_file)
    if not pdf_path or not str(pdf_path).lower().endswith(".pdf"):
        raise gr.Error("Please upload a valid PDF file.")

    try:
        combined_text, page_rows, status = transcribe_pdf_pages(
            str(pdf_path),
            engine,
            vision_json_path or None,
            resolve_model_source(trocr_model_choice),
        )
    except RuntimeError as exc:
        raise gr.Error(str(exc)) from exc

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tmp_file:
        tmp_file.write(combined_text)
        txt_output_path = tmp_file.name

    return combined_text, page_rows, status, txt_output_path


def summarize_samples(*sample_files: Sequence[str | None]) -> str:
    return summarize_uploaded_samples(sample_files)


def refresh_model_choices(selected_model: str | None) -> gr.Dropdown:
    choices = build_model_dropdown_choices()
    values = {value for _, value in choices}
    next_value = selected_model if selected_model in values else default_model_choice()
    return gr.update(choices=choices, value=next_value)


def run_finetune(
    model_name: str,
    epochs: int,
    freeze_decoder: bool,
    *sample_files: Sequence[str | None],
):
    log_lines: List[str] = []
    final_summary = ""

    def push(message: str) -> str:
        log_lines.append(message)
        return "\n".join(log_lines)

    try:
        for event in iter_finetune_events(
            sample_files,
            model_name=model_name,
            freeze_decoder=freeze_decoder,
            epochs=int(epochs),
        ):
            if event["type"] == "status":
                current_log = push(event["message"])
                yield current_log, final_summary, gr.update()
                continue

            if event["type"] == "progress":
                current_log = push(
                    f"Epoch {event['epoch']}/{event['epochs']} step {event['step']}/{event['steps']} "
                    f"completed. Loss: {event['loss']:.4f}. Overall progress: {event['percent']}%."
                )
                yield current_log, final_summary, gr.update()
                continue

            if event["type"] == "done":
                record = event["record"]
                final_summary = (
                    f"Model name: {record['name']}\n"
                    f"Saved to: {record['model_dir']}\n"
                    f"Lines used: {record['sample_count']}\n"
                    f"Best loss: {record['best_loss']:.4f}\n"
                    f"Decoder frozen: {record['freeze_decoder']}"
                )
                current_log = push("Fine-tuning finished. The new model is ready in the OCR tab.")
                yield current_log, final_summary, gr.update(
                    choices=build_model_dropdown_choices(),
                    value=record["model_dir"],
                )
                return
    except Exception as exc:
        current_log = push(f"Fine-tuning failed: {exc}")
        yield current_log, final_summary, gr.update(choices=build_model_dropdown_choices())


with gr.Blocks(title="Handwritten PDF OCR + Fine-Tune") as demo:
    gr.Markdown(
        """
        # Handwritten PDF OCR + Fine-Tune
        Use the OCR tab to transcribe handwritten PDFs. Use the fine-tune tab to upload your own handwriting,
        line by line, against the fixed sample texts and train a local TrOCR model with the decoder frozen.
        """
    )

    with gr.Tabs():
        with gr.Tab("OCR"):
            with gr.Row():
                pdf_input = gr.File(label="Upload PDF", file_types=[".pdf"], type="filepath")
                engine_input = gr.Radio(
                    label="OCR Engine",
                    choices=["TrOCR", "Vision"],
                    value="TrOCR",
                )

            with gr.Row():
                trocr_model_input = gr.Dropdown(
                    label="TrOCR Model",
                    choices=build_model_dropdown_choices(),
                    value=default_model_choice(),
                    info="Choose the base model or one of your fine-tuned handwriting models.",
                )
                refresh_models_button = gr.Button("Refresh Models")

            vision_path_input = gr.Textbox(
                label="Google Vision JSON Path (optional)",
                value=str(resolve_google_vision_credentials() or ""),
                placeholder="/absolute/path/to/your-google-vision.json",
                info="Leave empty if you already exported GOOGLE_APPLICATION_CREDENTIALS in the terminal.",
            )

            run_button = gr.Button("Transcribe PDF", variant="primary")

            combined_output = gr.Textbox(
                label="Combined Transcription",
                lines=20,
                buttons=["copy"],
            )
            status_output = gr.Textbox(label="Status")
            per_page_output = gr.Dataframe(
                headers=["Page", "Text"],
                datatype=["str", "str"],
                label="Per-Page Output",
                wrap=True,
            )
            download_output = gr.File(label="Download Transcription")

        with gr.Tab("Fine-Tune"):
            gr.Markdown(
                """
                Upload one image per line. Each uploaded image must match the text shown for that line exactly.
                You can leave some lines blank, but at least 3 lines are required to start training.
                """
            )

            model_name_input = gr.Textbox(
                label="Model Name",
                placeholder="My notebook handwriting",
            )

            with gr.Row():
                epochs_input = gr.Slider(
                    minimum=1,
                    maximum=6,
                    step=1,
                    value=3,
                    label="Epochs",
                )
                freeze_decoder_input = gr.Checkbox(
                    value=True,
                    label="Freeze decoder during fine-tuning",
                    info="Recommended for adapting the visual handwriting style while keeping the language decoder stable.",
                )

            sample_uploads: List[gr.File] = []
            with gr.Row():
                with gr.Column():
                    for index, text in enumerate(SAMPLE_TEXTS[:10], start=1):
                        gr.Markdown(f"**Line {index}**  \n`{text}`")
                        sample_uploads.append(
                            gr.File(
                                label=f"Upload line {index}",
                                file_types=["image"],
                                type="filepath",
                            )
                        )
                with gr.Column():
                    for index, text in enumerate(SAMPLE_TEXTS[10:], start=11):
                        gr.Markdown(f"**Line {index}**  \n`{text}`")
                        sample_uploads.append(
                            gr.File(
                                label=f"Upload line {index}",
                                file_types=["image"],
                                type="filepath",
                            )
                        )

            with gr.Row():
                summarize_button = gr.Button("Check Uploaded Lines")
                finetune_button = gr.Button("Start Fine-Tune", variant="primary")

            upload_summary_output = gr.Textbox(
                label="Upload Summary",
                lines=4,
            )
            training_log_output = gr.Textbox(
                label="Training Log",
                lines=18,
            )
            trained_model_output = gr.Textbox(
                label="Trained Model",
                lines=5,
            )

    run_button.click(
        fn=transcribe_pdf,
        inputs=[pdf_input, engine_input, trocr_model_input, vision_path_input],
        outputs=[combined_output, per_page_output, status_output, download_output],
    )

    summarize_button.click(
        fn=summarize_samples,
        inputs=sample_uploads,
        outputs=upload_summary_output,
    )

    finetune_button.click(
        fn=run_finetune,
        inputs=[model_name_input, epochs_input, freeze_decoder_input, *sample_uploads],
        outputs=[training_log_output, trained_model_output, trocr_model_input],
    )

    refresh_models_button.click(
        fn=refresh_model_choices,
        inputs=trocr_model_input,
        outputs=trocr_model_input,
    )


if __name__ == "__main__":
    demo.queue().launch()
