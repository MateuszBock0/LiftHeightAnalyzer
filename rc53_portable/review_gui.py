"""Tk visual review of flagged frames and image-derived front candidates."""
import tkinter as tk
from tkinter import ttk
from pathlib import Path
import cv2
from PIL import Image, ImageTk


class ReviewDialog:
    def __init__(self, root, video, rows, on_complete):
        self.video = Path(video)
        self.rows = rows
        self.on_complete = on_complete
        self.decisions = {}
        self.flagged = [i for i, row in enumerate(rows)
                        if row.get("review_status") == "REVIEW_JUMP" or row.get("aligned_y") is None]
        self.position = 0
        self.cap = cv2.VideoCapture(str(self.video))
        self.window = tk.Toplevel(root)
        self.window.title("RC5.3 — visual review")
        self.window.geometry("900x820")
        self.window.transient(root)
        self.window.grab_set()
        self.heading = tk.StringVar()
        self.explanation = tk.StringVar()
        ttk.Label(self.window, text="Visual review of unresolved frames",
                  font=("Segoe UI", 15, "bold")).pack(pady=(12, 4))
        ttk.Label(self.window, textvariable=self.heading).pack(pady=3)
        ttk.Label(self.window, textvariable=self.explanation, wraplength=850,
                  justify="center").pack(pady=4)
        self.image_label = ttk.Label(self.window)
        self.image_label.pack(pady=8)
        self.candidates = tk.Listbox(self.window, height=6, width=62, exportselection=False)
        self.candidates.pack(pady=6)
        controls = ttk.Frame(self.window)
        controls.pack(pady=10)
        ttk.Button(controls, text="Accept selected image candidate", command=self.accept).grid(row=0, column=0, padx=5)
        ttk.Button(controls, text="Keep HOLD", command=self.keep_hold).grid(row=0, column=1, padx=5)
        ttk.Button(controls, text="Next frame", command=self.next).grid(row=0, column=2, padx=5)
        ttk.Button(controls, text="Finish review", command=self.finish).grid(row=0, column=3, padx=5)
        self.render()

    def render(self):
        if not self.flagged:
            self.heading.set("No flagged frames.")
            self.explanation.set("No additional review is required. Frame 0 remains HOLD; no physical zero is inferred.")
            self.candidates.delete(0, tk.END)
            return
        frame_no = self.flagged[self.position]
        row = self.rows[frame_no]
        self.heading.set(f"Frame {frame_no} — review {self.position + 1}/{len(self.flagged)}")
        self.explanation.set(f"Original status: {row.get('review_status')} | detector status: {row.get('status')}. Orange lines are image-derived alternatives. Accept only a visible liquid-front candidate; otherwise keep HOLD.")
        self.candidates.delete(0, tk.END)
        candidates = row.get("candidates", [])
        for y, score in candidates:
            self.candidates.insert(tk.END, f"y = {float(y):.1f} px | detector score = {float(score):.3f}")
        if candidates:
            self.candidates.selection_set(0)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ok, frame = self.cap.read()
        if ok:
            frame = cv2.resize(frame, (540, 960))
            dy = float(row.get("dy") or 0.0)
            for y, score in candidates[:12]:
                yy = int(round(float(y) + dy))
                cv2.line(frame, (0, yy), (539, yy), (0, 165, 255), 1)
            if row.get("aligned_y") is not None:
                yy = int(round(float(row["aligned_y"]) + dy))
                cv2.line(frame, (0, yy), (539, yy), (0, 255, 0), 2)
            preview = cv2.resize(frame, (365, 649))
            preview = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
            self.photo = ImageTk.PhotoImage(Image.fromarray(preview))
            self.image_label.configure(image=self.photo)
        else:
            self.image_label.configure(text="Unable to decode this frame.")

    def accept(self):
        if not self.flagged:
            return
        selection = self.candidates.curselection()
        if not selection:
            self.explanation.set("No candidate selected. Keep HOLD or continue.")
            return
        frame_no = self.flagged[self.position]
        if frame_no == 0:
            self.explanation.set("Frame 0 cannot be accepted as a physical zero.")
            return
        candidates = self.rows[frame_no].get("candidates", [])
        self.decisions[frame_no] = float(candidates[selection[0]][0])
        self.next()

    def keep_hold(self):
        if self.flagged:
            self.decisions[self.flagged[self.position]] = None
            self.next()

    def next(self):
        if self.position + 1 < len(self.flagged):
            self.position += 1
            self.render()
        else:
            self.finish()

    def finish(self):
        self.cap.release()
        self.window.grab_release()
        self.window.destroy()
        self.on_complete(self.decisions)
