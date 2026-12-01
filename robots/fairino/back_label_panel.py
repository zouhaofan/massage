"""Live readings for the back label preview."""

import cv2
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont


PANEL_WIDTH = 428
VALUE_COLUMNS = (158, 251, 357)
LINE_NAMES = (("左内侧", "Left inner"), ("右内侧", "Right inner"),
              ("左外侧", "Left outer"), ("右外侧", "Right outer"))
LINE_COLORS = ("#66E3F0", "#C0ABFF", "#94E6A2", "#FFAE86")
LABEL_COLOR = "#FFF2B2"
POINT_COLOR = "#FFDB34"
LINE_BGR = tuple(ImageColor.getrgb(color)[::-1] for color in LINE_COLORS)
LABEL_BGR = ImageColor.getrgb(LABEL_COLOR)[::-1]
POINT_BGR = ImageColor.getrgb(POINT_COLOR)[::-1]


def _load_font(size, bold=False):
    weight = "Bold" if bold else "Regular"
    candidates = (
        (f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc", 2),
        ("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf", 0),
        ("/usr/share/fonts/truetype/arphic/uming.ttc", 0),
    )
    for path, index in candidates:
        try:
            return ImageFont.truetype(path, size, index=index), True
        except OSError:
            continue
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size), False
    except OSError:
        return ImageFont.load_default(), False


class BackLabelPanel:
    def __init__(self):
        self.title_font, self.chinese = _load_font(26, bold=True)
        self.text_font, _ = _load_font(16)
        self.value_font, _ = _load_font(22, bold=True)

    def _text(self, labels):
        return labels[0] if self.chinese else labels[1]

    def draw(self, view, errors, cumulative_means, matched_count, pose_detected):
        height, width = view.shape[:2]
        panel = Image.new("RGB", (PANEL_WIDTH, max(480, height)), "#101B25")
        draw = ImageDraw.Draw(panel)
        white = "#F1F6FB"
        muted = "#AFC1D1"
        average_color = "#85ECFA"
        draw.text((18, 18), self._text(("实时定位误差", "Live positioning error")), font=self.title_font, fill=white)
        draw.text((410, 32), "cm", font=self.text_font, fill=muted, anchor="rt")
        if not pose_detected:
            status = ("正在等待经线识别", "Waiting for meridian detection")
        elif not matched_count:
            status = ("正在识别背部的长条标签", "Looking for reference strips")
        else:
            status = (f"已匹配 {matched_count} / 4 条标签", f"Matched strips: {matched_count} / 4")
        draw.text((18, 60), self._text(status), font=self.text_font, fill=muted)

        draw.text((20, 104), self._text(("经线", "Meridian")), font=self.text_font, fill=muted)
        column_names = (("实时平均", "Live mean"), ("实时最大", "Live max"), ("累计均值", "Overall mean"))
        for idx, (x, name) in enumerate(zip(VALUE_COLUMNS, column_names)):
            draw.text((x, 104), self._text(name), font=self.text_font,
                      fill=average_color if idx == 2 else muted, anchor="mt")
        rows = errors if pose_detected else (None,) * len(LINE_NAMES)
        for idx, (name, color, error, cumulative_mean) in enumerate(
            zip(LINE_NAMES, LINE_COLORS, rows, cumulative_means)
        ):
            y = 135 + idx * 58
            draw.rounded_rectangle((18, y, 410, y + 49), radius=7, fill="#1B2B39")
            draw.rounded_rectangle((306, y, 410, y + 49), radius=7, fill="#16404A")
            draw.ellipse((30, y + 20, 38, y + 28), fill=color)
            draw.text((46, y + 12), self._text(name), font=self.text_font, fill=white)
            live_mean, live_max = error if error is not None else (None, None)
            for column, (x, value) in enumerate(zip(VALUE_COLUMNS, (live_mean, live_max, cumulative_mean))):
                missing = "—" if self.chinese else "--"
                number_color = average_color if column == 2 else white
                draw.text((x, y + 10), missing if value is None else f"{value:.2f}",
                          font=self.value_font, fill=muted if value is None else number_color, anchor="mt")

        draw.text((18, 378), self._text(("浅黄线 · 标签中心线", "Pale lines · strip centers")),
                  font=self.text_font, fill=LABEL_COLOR)
        draw.text((18, 405), self._text(("黄点 · 最上方经线采样点", "Yellow dots · top line samples")),
                  font=self.text_font, fill=POINT_COLOR)
        draw.text((18, 444), self._text(("— 暂无读数 · 累计均值每 5 秒更新", "-- No reading · Mean refreshes every 5 s")),
                  font=self.text_font, fill=muted)
        draw.text((410, 444), "Esc", font=self.text_font, fill=muted, anchor="rt")

        output = np.zeros((panel.height, width + PANEL_WIDTH, 3), dtype=np.uint8)
        output[:height, :width] = view
        output[:, width:] = cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGB2BGR)
        return output
