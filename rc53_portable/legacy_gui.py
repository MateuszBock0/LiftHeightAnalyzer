"""Original LiftHeightAnalyzer desktop shell, with the RC5.3 batch backend.
Layout derived directly from LiftHeightAnalyzer.py (RC5.2 desktop entry).
"""
import os, sys, json, queue, threading, traceback
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from batch_analysis import run_batch_analysis

APP_FOLDER = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
DEFAULT_EXPERIMENTS_FOLDER = APP_FOLDER / "Experiments"

class LiftHeightAnalyzerApp:
    def __init__(self, root):
        self.root = root

        self.root.title(
            "Lift Height Analyzer"
        )

        self.root.geometry(
            "900x650"
        )

        self.root.minsize(
            760,
            520
        )

        self.events = queue.Queue()
        self.worker_thread = None
        self.output_folder = None

        self.folder_var = tk.StringVar()

        # Empty directories may be omitted by ZIP/artifact packaging.
        try:
            DEFAULT_EXPERIMENTS_FOLDER.mkdir(exist_ok=True)
        except OSError:
            pass  # Read-only installs can still select a different folder.
        if DEFAULT_EXPERIMENTS_FOLDER.exists():
            self.folder_var.set(
                str(
                    DEFAULT_EXPERIMENTS_FOLDER
                )
            )

        self.status_var = tk.StringVar(
            value="Select the folder containing experiment subfolders."
        )

        self.video_var = tk.StringVar(
            value="No analysis running."
        )

        self.build_ui()
        self.root.title("Lift Height Analyzer v2.0 RC5.3.6")

        self.root.after(
            100,
            self.poll_events
        )

    def build_ui(self):
        main = ttk.Frame(
            self.root,
            padding=16
        )

        main.pack(
            fill="both",
            expand=True
        )

        title = ttk.Label(
            main,
            text="Lift Height Analyzer",
            font=(
                "Segoe UI",
                18,
                "bold"
            ),
        )

        title.pack(
            anchor="w",
            pady=(0, 8)
        )

        description = ttk.Label(
            main,
            text=(
                "Select the folder that contains your experiment folders. "
                "Each experiment folder should contain one or more MP4 files."
            ),
            wraplength=820,
        )

        description.pack(
            anchor="w",
            pady=(0, 14)
        )

        folder_frame = ttk.LabelFrame(
            main,
            text="Experiments folder",
            padding=10,
        )

        folder_frame.pack(
            fill="x"
        )

        folder_entry = ttk.Entry(
            folder_frame,
            textvariable=self.folder_var,
        )

        folder_entry.pack(
            side="left",
            fill="x",
            expand=True,
            padx=(0, 8)
        )

        self.select_button = ttk.Button(
            folder_frame,
            text="Select folder...",
            command=self.select_folder,
        )

        self.select_button.pack(
            side="right"
        )

        button_frame = ttk.Frame(
            main
        )

        button_frame.pack(
            fill="x",
            pady=(12, 8)
        )

        self.start_button = ttk.Button(
            button_frame,
            text="Start analysis",
            command=self.start_analysis,
        )

        self.start_button.pack(
            side="left"
        )

        self.open_button = ttk.Button(
            button_frame,
            text="Open results folder",
            command=self.open_results,
            state="disabled",
        )

        self.open_button.pack(
            side="left",
            padx=(8, 0)
        )

        progress_frame = ttk.LabelFrame(
            main,
            text="Progress",
            padding=10,
        )

        progress_frame.pack(
            fill="x",
            pady=(6, 8)
        )

        ttk.Label(
            progress_frame,
            textvariable=self.video_var,
        ).pack(
            anchor="w",
            pady=(0, 4)
        )

        self.current_progress = ttk.Progressbar(
            progress_frame,
            orient="horizontal",
            mode="determinate",
            maximum=100.0,
        )

        self.current_progress.pack(
            fill="x",
            pady=(0, 8)
        )

        ttk.Label(
            progress_frame,
            text="Overall videos",
        ).pack(
            anchor="w"
        )

        self.overall_progress = ttk.Progressbar(
            progress_frame,
            orient="horizontal",
            mode="determinate",
            maximum=100.0,
        )

        self.overall_progress.pack(
            fill="x",
            pady=(4, 0)
        )

        ttk.Label(
            main,
            textvariable=self.status_var,
        ).pack(
            anchor="w",
            pady=(4, 6)
        )

        log_frame = ttk.LabelFrame(
            main,
            text="Analysis log",
            padding=8,
        )

        log_frame.pack(
            fill="both",
            expand=True
        )

        self.log_text = tk.Text(
            log_frame,
            wrap="word",
            height=16,
            state="disabled",
        )

        scrollbar = ttk.Scrollbar(
            log_frame,
            orient="vertical",
            command=self.log_text.yview,
        )

        self.log_text.configure(
            yscrollcommand=scrollbar.set
        )

        self.log_text.pack(
            side="left",
            fill="both",
            expand=True
        )

        scrollbar.pack(
            side="right",
            fill="y"
        )

    def select_folder(self):
        initial = (
            self.folder_var.get()
            if self.folder_var.get()
            else str(APP_FOLDER)
        )

        selected = filedialog.askdirectory(
            parent=self.root,
            title=(
                "Select folder containing experiment subfolders"
            ),
            initialdir=initial,
        )

        if selected:
            self.folder_var.set(
                selected
            )
            self.status_var.set(
                "Ready to analyse."
            )

    def append_log(self, message):
        self.log_text.configure(
            state="normal"
        )

        self.log_text.insert(
            "end",
            str(message) + "\n"
        )

        self.log_text.see(
            "end"
        )

        self.log_text.configure(
            state="disabled"
        )

    def start_analysis(self):
        if (
            self.worker_thread is not None
            and self.worker_thread.is_alive()
        ):
            return

        folder_text = (
            self.folder_var.get().strip()
        )

        if not folder_text:
            messagebox.showerror(
                "No folder selected",
                "Please select the experiments folder first.",
                parent=self.root,
            )
            return

        folder = Path(folder_text)

        if not folder.exists():
            messagebox.showerror(
                "Folder not found",
                (
                    "The selected folder does not exist:\n\n"
                    f"{folder}"
                ),
                parent=self.root,
            )
            return

        self.start_button.configure(
            state="disabled"
        )

        self.select_button.configure(
            state="disabled"
        )

        self.open_button.configure(
            state="disabled"
        )

        self.current_progress["value"] = 0
        self.overall_progress["value"] = 0

        self.status_var.set(
            "Analysis running..."
        )

        self.video_var.set(
            "Preparing analysis..."
        )

        self.log_text.configure(
            state="normal"
        )

        self.log_text.delete(
            "1.0",
            "end"
        )

        self.log_text.configure(
            state="disabled"
        )

        self.output_folder = None

        self.worker_thread = threading.Thread(
            target=self.analysis_worker,
            args=(folder,),
            daemon=True,
        )

        self.worker_thread.start()

    def analysis_worker(self, folder):
        try:
            output = run_batch_analysis(
                folder,
                log_callback=lambda message:
                    self.events.put(
                        (
                            "log",
                            message
                        )
                    ),
                progress_callback=lambda payload:
                    self.events.put(
                        (
                            "progress",
                            payload
                        )
                    ),
            )

            self.events.put(
                (
                    "success",
                    str(output)
                )
            )

        except Exception:
            self.events.put(
                (
                    "error",
                    traceback.format_exc()
                )
            )

    def poll_events(self):
        try:
            while True:
                event_type, payload = (
                    self.events.get_nowait()
                )

                if event_type == "log":
                    self.append_log(
                        payload
                    )

                elif event_type == "progress":
                    self.update_progress(
                        payload
                    )

                elif event_type == "success":
                    self.output_folder = Path(
                        payload
                    )

                    self.start_button.configure(
                        state="normal"
                    )

                    self.select_button.configure(
                        state="normal"
                    )

                    self.open_button.configure(
                        state="normal"
                    )

                    self.current_progress[
                        "value"
                    ] = 100

                    self.overall_progress[
                        "value"
                    ] = 100

                    summary = json.loads((self.output_folder / "summary.json").read_text(encoding="utf-8"))
                    if summary["failed"]:
                        outcome = f"Analysis finished with {summary['failed']} failed recording(s)."
                    elif summary.get("qa_review",0):
                        outcome = f"Analysis finished — {summary['qa_review']} recording(s) require QA review."
                    else:
                        outcome = "Analysis finished successfully."
                    self.status_var.set(outcome)

                    self.video_var.set(
                        "Finished."
                    )

                    self.append_log(
                        (
                            "\nFINISHED\nResults: "
                            f"{self.output_folder}"
                        )
                    )

                    messagebox.showinfo(
                        "Analysis finished",
                        (
                            f"{outcome}\n\n"
                            f"Results:\n{self.output_folder}"
                        ),
                        parent=self.root,
                    )

                elif event_type == "error":
                    self.start_button.configure(
                        state="normal"
                    )

                    self.select_button.configure(
                        state="normal"
                    )

                    self.status_var.set(
                        "Analysis failed."
                    )

                    self.video_var.set(
                        "Stopped because of an error."
                    )

                    self.append_log(
                        "\nERROR:\n" + payload
                    )

                    messagebox.showerror(
                        "Analysis failed",
                        (
                            "The analysis stopped because of an error.\n\n"
                            "See the analysis log for details."
                        ),
                        parent=self.root,
                    )

        except queue.Empty:
            pass

        self.root.after(
            100,
            self.poll_events
        )

    def update_progress(self, payload):
        stage = payload.get(
            "stage",
            ""
        )

        percent = float(
            payload.get(
                "percent",
                0.0
            )
        )

        video_index = int(
            payload.get(
                "video_index",
                0
            )
        )

        total_videos = int(
            payload.get(
                "total_videos",
                0
            )
        )

        video_name = payload.get(
            "video_name",
            ""
        )

        folder_name = payload.get(
            "folder_name",
            ""
        )

        if stage == "live":
            self.current_progress["value"] = percent
            self.overall_progress["value"] = 100 * (video_index - 1 + percent / 100) / max(1, total_videos)
            self.video_var.set(f"Video {video_index}/{total_videos}: {folder_name} | {video_name} | {payload['phase']}")

        elif stage == "archive":
            self.current_progress["value"] = percent
            self.video_var.set(payload["phase"])

        elif stage == "video_start":
            self.current_progress[
                "value"
            ] = 0

            self.video_var.set(
                (
                    f"Video {video_index}/{total_videos}: "
                    f"{folder_name} | {video_name}"
                )
            )

        elif stage == "measure":
            # Measurement occupies first half of current-video
            # progress.
            self.current_progress[
                "value"
            ] = 0.5 * percent

        elif stage == "write":
            # Marked-video writing occupies second half.
            self.current_progress[
                "value"
            ] = 50.0 + 0.5 * percent

        elif stage in (
            "video_done",
            "video_failed",
        ):
            self.current_progress[
                "value"
            ] = 100

            if total_videos > 0:
                self.overall_progress[
                    "value"
                ] = (
                    100.0
                    * video_index
                    / total_videos
                )

        elif stage == "all_done":
            self.current_progress[
                "value"
            ] = 100

            self.overall_progress[
                "value"
            ] = 100

    def open_results(self):
        if (
            self.output_folder is None
            or not self.output_folder.exists()
        ):
            return

        try:
            if os.name == "nt":
                os.startfile(
                    str(
                        self.output_folder
                    )
                )
            elif sys.platform == "darwin":
                import subprocess
                subprocess.Popen(
                    [
                        "open",
                        str(
                            self.output_folder
                        )
                    ]
                )
            else:
                import subprocess
                subprocess.Popen(
                    [
                        "xdg-open",
                        str(
                            self.output_folder
                        )
                    ]
                )

        except Exception as error:
            messagebox.showerror(
                "Could not open folder",
                str(error),
                parent=self.root,
            )



def gui():
    root = tk.Tk()
    LiftHeightAnalyzerApp(root)
    root.mainloop()


def gui_self_test():
    root = tk.Tk()
    try:
        app = LiftHeightAnalyzerApp(root)
        root.update_idletasks()
        assert app.start_button.cget("text") == "Start analysis"
        assert app.select_button.cget("text") == "Select folder..."
        assert app.open_button.cget("text") == "Open results folder"
        assert str(app.open_button.cget("state")) == "disabled"
        app.update_progress(dict(stage="live", percent=50, video_index=2, total_videos=4, video_name="test.mp4", folder_name="A", phase="Measuring"))
        assert float(app.current_progress["value"]) == 50
        assert float(app.overall_progress["value"]) == 37.5
        app.append_log("GUI regression")
        assert "GUI regression" in app.log_text.get("1.0", "end")
    finally:
        root.destroy()

