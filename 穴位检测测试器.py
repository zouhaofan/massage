#!/home/franka/massage/env/.venv/bin/python
"""Desktop UI for random DMD-BAK meridian evaluation."""
import json
import queue
import secrets
import subprocess
import threading
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

from PIL import Image, ImageTk


ROOT = Path(__file__).resolve().parent
RUNNER = ROOT / "运行穴位检测测试.sh"
RUNS = ROOT / "analysis" / "dmd_bak_gui_runs"


def percent(value):
    return "—" if value is None else f"{100 * value:.2f}%"


def centimeters(value):
    return "—" if value is None else f"{value:.2f} cm"


class EvaluationApp:
    def __init__(self, root):
        self.root = root
        self.root.title("DMD-BAK 穴位检测测试器")
        self.root.geometry("1260x860")
        self.root.minsize(1100, 720)
        self.events = queue.Queue()
        self.process = None
        self.log = []
        self.output = None
        self.previews = []
        self.preview_index = 0
        self.photo = None

        main = ttk.Frame(root, padding=16)
        main.pack(fill="both", expand=True)
        ttk.Label(main, text="DMD-BAK 穴位检测测试", font=("Sans", 17, "bold")).pack(anchor="w")
        ttk.Label(main, text="随机抽取有效图片；按标注穴位到最近预测内侧经线的距离计分。假定背部框宽 36 cm。", wraplength=1180).pack(anchor="w", pady=(4, 12))

        controls = ttk.Frame(main)
        controls.pack(fill="x")
        ttk.Label(controls, text="测试图片数").pack(side="left")
        self.count_var = tk.StringVar(value="100")
        self.count_entry = ttk.Entry(controls, width=9, textvariable=self.count_var)
        self.count_entry.pack(side="left", padx=(7, 20))
        ttk.Label(controls, text="结果展示数").pack(side="left")
        self.preview_var = tk.StringVar(value="10")
        self.preview_entry = ttk.Entry(controls, width=9, textvariable=self.preview_var)
        self.preview_entry.pack(side="left", padx=(7, 20))
        self.start_button = ttk.Button(controls, text="开始测试", command=self.start)
        self.start_button.pack(side="left")
        ttk.Label(controls, text="可输入 0；展示数必须 ≤ 测试数。", foreground="#555555").pack(side="left", padx=20)

        self.status = tk.StringVar(value="准备就绪")
        ttk.Label(main, textvariable=self.status).pack(anchor="w", pady=(13, 4))
        self.progress = ttk.Progressbar(main, mode="determinate")
        self.progress.pack(fill="x")

        results = ttk.LabelFrame(main, text="测试指标", padding=10)
        results.pack(fill="x", pady=(12, 8))
        self.metrics = tk.StringVar(value="运行后在这里显示准确率、静态定位误差和样本数量。")
        ttk.Label(results, textvariable=self.metrics, justify="left", wraplength=1180).pack(anchor="w")

        gallery = ttk.LabelFrame(main, text="随机展示：原图 / 数据集标注 / 实际检测", padding=8)
        gallery.pack(fill="both", expand=True)
        nav = ttk.Frame(gallery)
        nav.pack(fill="x")
        self.prev_button = ttk.Button(nav, text="上一张", command=lambda: self.show_preview(self.preview_index - 1), state="disabled")
        self.prev_button.pack(side="left")
        self.preview_label = tk.StringVar(value="展示数为 0 时不显示图片")
        ttk.Label(nav, textvariable=self.preview_label).pack(side="left", padx=16)
        self.next_button = ttk.Button(nav, text="下一张", command=lambda: self.show_preview(self.preview_index + 1), state="disabled")
        self.next_button.pack(side="left")
        self.image_label = ttk.Label(gallery, anchor="center")
        self.image_label.pack(fill="both", expand=True, pady=(8, 0))

        ttk.Label(main, text="厘米值是按 36 cm 假定背宽换算的静态二维距离，不能代表动态定位误差。", foreground="#555555").pack(anchor="w", pady=(8, 0))
        self.root.after(100, self.poll)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def start(self):
        try:
            count = int(self.count_var.get().strip())
            display = int(self.preview_var.get().strip())
        except ValueError:
            messagebox.showerror("输入错误", "测试图片数和结果展示数都必须是非负整数。")
            return
        if count < 0 or display < 0 or display > count:
            messagebox.showerror("输入错误", "两个数都不能小于 0，且展示数必须小于或等于测试数。")
            return
        RUNS.mkdir(parents=True, exist_ok=True)
        run_name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.output = RUNS / run_name
        self.previews = []
        self.photo = None
        self.image_label.configure(image="")
        self.preview_label.set("测试中…")
        self.prev_button.configure(state="disabled")
        self.next_button.configure(state="disabled")
        self.log = []
        self.metrics.set("正在准备数据…")
        self.status.set("正在筛选有效图片…")
        self.progress.configure(maximum=max(count, 1), value=0)
        self.start_button.configure(state="disabled")
        self.count_entry.configure(state="disabled")
        self.preview_entry.configure(state="disabled")
        command = [str(RUNNER), "--count", str(count), "--preview-count", str(display),
                   "--seed", str(secrets.randbits(63)), "--output", str(self.output)]
        try:
            self.process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                            stderr=subprocess.STDOUT, text=True, bufsize=1)
        except OSError as exc:
            self.finish_error(str(exc))
            return
        threading.Thread(target=self.read_process, args=(self.process,), daemon=True).start()

    def read_process(self, process):
        for line in process.stdout:
            self.events.put(("line", line.rstrip()))
        self.events.put(("exit", process.wait()))

    def poll(self):
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "line":
                    try:
                        event = json.loads(value)
                    except json.JSONDecodeError:
                        self.log.append(value)
                        self.log = self.log[-12:]
                        continue
                    if event.get("event") == "ready":
                        self.status.set(f"有效图片 {event['eligible']} 张；可配对图片 {event['paired']} 张。正在开始检测…")
                    elif event.get("event") == "device":
                        self.status.set(f"正在使用 {event['name'].upper()} 检测…")
                    elif event.get("event") == "progress":
                        self.progress["value"] = event["done"]
                        self.status.set(f"已测试 {event['done']}/{event['total']} 张")
                elif kind == "exit":
                    self.process = None
                    if value == 0:
                        self.finish_success()
                    else:
                        self.finish_error("\n".join(self.log[-5:]) or f"检测进程退出，代码 {value}")
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def finish_success(self):
        try:
            summary = json.loads((self.output / "summary.json").read_text(encoding="utf-8"))
            self.previews = json.loads((self.output / "previews.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            self.finish_error(f"读取测试结果失败：{exc}")
            return
        self.unlock()
        count = summary["sample"]
        if count == 0:
            self.metrics.set("测试图片数为 0：未运行检测，准确率和定位误差暂无结果。")
        else:
            points = summary["point_count"]
            misses = count - summary["detected"]
            accuracy = summary["point_accuracy"]
            error = summary["static_error_cm_detected_only"] or {}
            self.metrics.set(
                f"有效测试 {count} 张；标注穴位 {points:,} 个；检出经线 {summary['detected']} 张，未检出 {misses} 张。\n"
                f"距离 ≤ 背部框宽 5%：{percent(accuracy['5pct_width'])}    "
                f"≤ 10%：{percent(accuracy['10pct_width'])}    "
                f"≤ 15%：{percent(accuracy['15pct_width'])}\n"
                f"假定背宽 36 cm：静态误差中位数 {centimeters(error.get('median'))}，"
                f"平均 {centimeters(error.get('mean'))}，90% 分位 {centimeters(error.get('p90'))}，"
                f"95% 分位 {centimeters(error.get('p95'))}；"
                f"全部穴位中 ≤ 3 cm：{percent(summary['within_3cm_all_points'])}。"
            )
        self.status.set(f"测试完成。结果保存于 {self.output}")
        if self.previews:
            self.show_preview(0)
        else:
            self.preview_label.set("本次没有展示图片")

    def finish_error(self, detail):
        self.unlock()
        self.status.set("测试未完成")
        self.metrics.set(detail)
        self.preview_label.set("无展示图片")
        messagebox.showerror("测试失败", detail)

    def unlock(self):
        self.start_button.configure(state="normal")
        self.count_entry.configure(state="normal")
        self.preview_entry.configure(state="normal")

    def show_preview(self, index):
        if not 0 <= index < len(self.previews):
            return
        item = self.previews[index]
        try:
            with Image.open(item["preview"]) as image:
                image = image.convert("RGB")
                image.thumbnail((1150, 520))
                self.photo = ImageTk.PhotoImage(image)
        except OSError as exc:
            self.preview_label.set(f"无法读取展示图片：{exc}")
            return
        self.preview_index = index
        self.image_label.configure(image=self.photo)
        self.preview_label.set(f"{index + 1}/{len(self.previews)}  ·  原图 / 标注 / 预测  ·  {Path(item['image']).name}")
        self.prev_button.configure(state="normal" if index > 0 else "disabled")
        self.next_button.configure(state="normal" if index + 1 < len(self.previews) else "disabled")

    def close(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
        self.root.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    EvaluationApp(window)
    window.mainloop()
