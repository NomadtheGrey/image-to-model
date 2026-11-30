"""Gradio web application for Image-to-3D model conversion (CPU-only)."""
import os
import glob
import queue
import threading
import time
from pathlib import Path
from typing import List

import gradio as gr
import config
import engines
import photo_texture


def get_history_files() -> List[str]:
    """Scan the output folder and return filenames sorted by newest first."""
    output_dir = Path(config.OUTPUT_DIR)
    glb_files = sorted(output_dir.glob("*.glb"), key=os.path.getmtime, reverse=True)
    return [f.name for f in glb_files]


def sibling_obj_path(glb_path: str):
    """OBJ twin of a GLB, including a _textured.glb — whose twin is the
    plain .obj, since the textured version is GLB-only."""
    stem = glb_path
    if stem.endswith("_textured.glb"):
        stem = stem[: -len("_textured.glb")] + ".glb"
    obj_path = stem.replace(".glb", ".obj")
    return obj_path if os.path.exists(obj_path) else None


def on_generate(
    image_path: str,
    remove_bg: bool,
    foreground_ratio: float,
    mc_resolution: int,
    project_texture: bool,
    progress=gr.Progress(track_tqdm=True),
):
    """Handle generation button click, streaming live status to the UI.

    This is a generator on purpose: the engine runs in a worker thread and
    posts every stage change to a queue, and each post becomes a status
    line the user can read while the run continues. When a stage runs long
    without posting (the mesh carve is one call), a heartbeat re-posts the
    current stage with an elapsed counter — a status that visibly ticks is
    how the user tells "working" from "hung" without opening Task Manager.
    """
    if not image_path:
        yield None, None, None, "Please upload an image before clicking Generate.", gr.update()
        return

    events: "queue.Queue[tuple[float, str]]" = queue.Queue()
    result = {}

    def run_engine():
        try:
            # UI strictly calls engines.generate — never the engine directly.
            result["glb_path"] = engines.generate(
                image_path=image_path,
                remove_bg=remove_bg,
                foreground_ratio=foreground_ratio,
                mc_resolution=int(mc_resolution),
                progress_callback=lambda val, msg: events.put((val, msg)),
                export_obj=True,
            )
        except Exception as exc:  # reported on the handler thread below
            result["error"] = exc

    worker = threading.Thread(target=run_engine, daemon=True)
    started = time.time()
    worker.start()

    last_msg = "Starting generation..."
    while worker.is_alive():
        try:
            val, msg = events.get(timeout=2.0)
            last_msg = msg
            progress(val, desc=msg)
            yield gr.update(), gr.update(), gr.update(), msg, gr.update()
        except queue.Empty:
            elapsed = int(time.time() - started)
            yield (
                gr.update(),
                gr.update(),
                gr.update(),
                f"{last_msg} — {elapsed}s elapsed",
                gr.update(),
            )
    worker.join()

    if "error" in result:
        exc = result["error"]
        print(f"[app] Error: {exc}")
        yield None, None, None, f"Generation failed: {exc}", gr.update()
        return

    glb_path = result["glb_path"]

    # Photo projection: stamp the input photo onto the mesh as a texture
    # map, so the faces the camera saw get photographic detail instead of
    # the model's smeared vertex colors. The textured file is a second GLB
    # next to the plain one; the plain model is always kept. A projection
    # failure never fails the generation — it just falls back to the plain
    # model and says so.
    preview_path = glb_path
    texture_note = ""
    if project_texture:
        input_path = glb_path.replace(".glb", "_input.png")
        if os.path.exists(input_path):
            yield (
                gr.update(),
                gr.update(),
                gr.update(),
                "Projecting your photo onto the model as a texture...",
                gr.update(),
            )
            try:
                textured_path = glb_path.replace(".glb", "_textured.glb")
                photo_texture.project_file(glb_path, input_path, textured_path)
                preview_path = textured_path
                texture_note = (
                    f" Textured version: output/{os.path.basename(textured_path)} "
                    "(your photo's pixels on the front; the unseen back keeps "
                    "the model's own colors). The plain model is saved too."
                )
            except Exception as exc:  # noqa: BLE001 — texture is best-effort
                print(f"[app] Texture projection failed, keeping plain model: {exc}")
                texture_note = " (Photo-texture step failed; showing the plain model.)"
        else:
            texture_note = " (No input image saved for the texture step; showing the plain model.)"

    obj_path = sibling_obj_path(preview_path)

    filename = os.path.basename(preview_path)
    elapsed = int(time.time() - started)
    status_msg = (
        f"Done in {elapsed}s! Generated 3D model saved to output/{filename}."
        f"{texture_note}"
    )

    # Refresh history list
    updated_history = get_history_files()
    yield (
        preview_path,    # 3D preview
        preview_path,    # Download GLB
        obj_path,        # Download OBJ (plain twin; textured is GLB-only)
        status_msg,      # Status text
        gr.update(choices=updated_history, value=filename),
    )


def on_select_history(selected_name: str):
    """Load an existing model from the output folder into the viewer and downloaders."""
    if not selected_name:
        return None, None, None, "Select a model from the history list."

    glb_path = str(Path(config.OUTPUT_DIR) / selected_name)
    if not os.path.exists(glb_path):
        return None, None, None, f"File not found: {selected_name}"

    return (
        glb_path,
        glb_path,
        sibling_obj_path(glb_path),
        f"Previewing saved model: {selected_name}",
    )


def on_refresh_history():
    """Refresh the history dropdown choices."""
    history_files = get_history_files()
    latest = history_files[0] if history_files else None
    return gr.update(choices=history_files, value=latest)


def on_page_load():
    """Put the newest saved model straight into the preview when the page opens.

    The preview used to start as an empty grey box until the user clicked
    Load or ran a fresh generation — so anyone reopening the app after a
    run saw nothing and concluded the app had no preview at all. Now the
    latest model is in the viewer the moment the page opens. When output/
    is empty the pane stays empty and the Ready text stays put.
    """
    history_files = get_history_files()
    if not history_files:
        return None, None, None, gr.update()

    glb_path = str(Path(config.OUTPUT_DIR) / history_files[0])
    if not os.path.exists(glb_path):
        return None, None, None, gr.update()

    return (
        glb_path,
        glb_path,
        sibling_obj_path(glb_path),
        f"Previewing saved model: {history_files[0]}",
    )


def create_ui():
    """Build the Gradio UI blocks."""
    custom_css = """
    .gradio-container { max-width: 1200px !important; margin: 0 auto; }
    #status-box { font-weight: 500; font-size: 1.05rem; }
    """

    with gr.Blocks(title="Local Image-to-3D Converter") as demo:
        gr.Markdown(
            """
            # Local Image-to-3D Converter
            Convert single-object photos or illustrations into 3D models (`.glb` & `.obj`) using **TripoSR**.
            *Running 100% locally on CPU (AMD Ryzen / Integrated Radeon).*
            """
        )

        with gr.Row():
            # Left column: Controls and Image upload
            with gr.Column(scale=5):
                input_image = gr.Image(
                    label="Input Image (single object on plain background works best)",
                    type="filepath",
                    sources=["upload", "clipboard"],
                )
                
                with gr.Group():
                    remove_bg_toggle = gr.Checkbox(
                        label="Remove Background (rembg)",
                        value=config.TRIPOSR_CONFIG.get("default_remove_bg", True),
                        info="Automatically isolates the main object from the background.",
                    )
                    texture_toggle = gr.Checkbox(
                        label="Project photo as texture",
                        value=True,
                        info="Stamps your photo's real pixels onto the model as a texture map — a sharp front instead of the model's smeared colors. The unseen back keeps the model's own paint. Saves a _textured.glb next to the plain one.",
                    )
                    with gr.Accordion("Advanced Settings", open=False):
                        foreground_ratio = gr.Slider(
                            label="Foreground Subject Ratio",
                            minimum=0.5,
                            maximum=1.0,
                            value=config.TRIPOSR_CONFIG.get("default_foreground_ratio", 0.85),
                            step=0.05,
                            info="Bounding box scale of the object on the canvas.",
                        )
                        mc_resolution = gr.Slider(
                            label="Mesh Resolution (Marching Cubes)",
                            minimum=64,
                            maximum=256,
                            value=config.TRIPOSR_CONFIG.get("default_mc_resolution", 256),
                            step=32,
                            info="256 is highest quality. 128 or 160 is faster on CPU.",
                        )

                generate_btn = gr.Button("Generate 3D Model", variant="primary", size="lg")
                status_box = gr.Markdown(
                    "Ready. Upload an image and click Generate. The status "
                    "line here narrates every stage as it happens — on the "
                    "very first run that includes one-time model downloads "
                    "(about 1.8 GB total); later runs skip those.",
                    elem_id="status-box",
                )

            # Right column: 3D Preview and Downloads
            with gr.Column(scale=6):
                model_preview = gr.Model3D(
                    label="3D Model Preview — drag to orbit, scroll to zoom",
                    interactive=True,
                    height=480,
                )
                with gr.Row():
                    download_glb = gr.File(label="Download .GLB Model", interactive=False)
                    download_obj = gr.File(label="Download .OBJ Model", interactive=False)

        # Bottom section: Generation History
        gr.Markdown("---")
        with gr.Row():
            with gr.Column():
                gr.Markdown("### Output History")
                with gr.Row():
                    history_dropdown = gr.Dropdown(
                        label="Saved Models in output/",
                        choices=get_history_files(),
                        value=get_history_files()[0] if get_history_files() else None,
                        scale=4,
                    )
                    refresh_history_btn = gr.Button("Refresh History", scale=1)
                load_history_btn = gr.Button("Load Selected Model", variant="secondary")

        # Event handlers
        # Load the newest saved model into the preview as soon as the page
        # opens — the viewer is never an empty box when a model exists.
        demo.load(
            fn=on_page_load,
            inputs=[],
            outputs=[model_preview, download_glb, download_obj, status_box],
        )

        generate_btn.click(
            fn=on_generate,
            inputs=[input_image, remove_bg_toggle, foreground_ratio, mc_resolution, texture_toggle],
            outputs=[model_preview, download_glb, download_obj, status_box, history_dropdown],
        )

        load_history_btn.click(
            fn=on_select_history,
            inputs=[history_dropdown],
            outputs=[model_preview, download_glb, download_obj, status_box],
        )

        history_dropdown.change(
            fn=on_select_history,
            inputs=[history_dropdown],
            outputs=[model_preview, download_glb, download_obj, status_box],
        )

        refresh_history_btn.click(
            fn=on_refresh_history,
            inputs=[],
            outputs=[history_dropdown],
        )

    return demo, custom_css


if __name__ == "__main__":
    app, custom_css = create_ui()
    app.queue(max_size=2)
    app.launch(
        server_name=config.SERVER_NAME,
        server_port=config.SERVER_PORT,
        inbrowser=True,
        css=custom_css,
    )
