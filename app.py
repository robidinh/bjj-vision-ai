"""Stage 6: upload UI.    python app.py"""
import gradio as gr
import pandas as pd

from bjjvision.pipeline import run


def analyse(video):
    if video is None:
        raise gr.Error("Upload a video first.")
    try:
        timeline = run(video)
    except FileNotFoundError as e:
        raise gr.Error(str(e)) from e
    return (pd.DataFrame(timeline["segments"]), timeline["seconds_per_label"],
            pd.DataFrame(timeline["submissions"], columns=["label", "start", "end"]))


demo = gr.Interface(
    fn=analyse,
    inputs=gr.Video(label="Match or roll"),
    outputs=[gr.Dataframe(label="Timeline (seconds)"), gr.JSON(label="Seconds per position"),
             gr.Dataframe(label="Submissions (seconds)")],
    title="BJJ position recognition",
)

if __name__ == "__main__":
    demo.launch()
