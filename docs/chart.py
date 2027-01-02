"""Draw the chart of the README, in English and Japanese, for the light and the dark theme: docs/images/performance*.svg.

The numbers are those of docs/benchmarks.md."""
from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parent / "images"
THEMES = {"": dict(text="#1f2328", quiet="#59636e", line="#d1d9e0", hiju="#257de0", other="#929ba5"),
          "-dark": dict(text="#f0f6fc", quiet="#9198a1", line="#3d444d", hiju="#338ced", other="#656c76")}
TITLES = {"": "Speed of HIJU and other software on a Ryzen AI 7 PRO 350", "-ja": "Ryzen AI 7 PRO 350 での HIJU と他のソフトウェアの速度"}
CHARTS = [({"": ("1,024-token prompt", "Decode (tokens/s)", "Prefill (tokens/s)"),
            "-ja": ("1,024 トークンの入力", "生成速度（トークン/秒）", "prefill（トークン/秒）")},
           [("LFM3-1.7B", [("HIJU", 95, 7270), ("HIJU + DFlash2", 125, 6020), ("Artlite", 73, 7410), ("FastFlowLM", 44, 7800)]),
            ("Qwen3-1.7B", [("HIJU", 69, 5390), ("FastFlowLM", 42, 866)]),
            ("Qwen3.5-4B", [("HIJU", 47, 2590), ("Artlite", 35, 2280), ("FastFlowLM", 21, 1970)])]),
          ({"": ("Screenshot", "12 questions (seconds, lower is better)", "3 or 4 bounding boxes (seconds, lower is better)"),
            "-ja": ("スクリーンショット", "12 問の回答（秒、短いほど高速）", "バウンディングボックス 3〜4 個（秒、短いほど高速）")},
           [("H2O-Lightning-4B", [("HIJU", 0.85, 3.99), ("Ryzen AI Software", 4.96, 16.9)]),
            ("pplx-decider-flash-v1.2", [("HIJU", 0.87, None), ("Ryzen AI Software", 3.12, None)])])]  # None: the model has no such questions
WIDTH, NAMES, PANELS, LONGEST = 880, 150, (272, 584), 228  # the columns, and the length of the longest bar
BAR, ROW, GROUP = 14, 20, 14


def chart(language, c):
    out, y = [], 14

    def text(x, y, s, strong=False, kind="t"):
        out.append(f'<text x="{x:.1f}" y="{y}" class="{kind}{" b" if strong else ""}">{escape(s)}</text>')

    for heads, models in CHARTS:
        for x, head in zip((0, *PANELS), heads[language]):
            text(x, y, head, x > 0, "t" if x else "q")
        y += 12
        top, most = y, [max(row[i] or 0 for _, rows in models for row in rows) for i in (1, 2)]
        for model, rows in models:
            text(0, y + 11, model, True)
            for name, *values in rows:
                ours = name.startswith("HIJU")
                text(NAMES, y + 11, name, ours, "t" if ours else "q")
                for x, value, full in zip(PANELS, values, most):
                    if value is None:
                        text(x + 7, y + 11, "–", kind="q")
                        continue
                    length = LONGEST * value / full
                    out.append(f'<path d="M{x} {y}h{length - 4:.1f}q4 0 4 4v{BAR - 8}q0 4 -4 4h{4 - length:.1f}z" fill="{c["hiju" if ours else "other"]}"/>')
                    text(x + length + 7, y + 11, f"{value:,}")
                y += ROW
            y += GROUP
        y -= ROW - BAR + GROUP
        out += [f'<path d="M{x - .5} {top - 3}V{y + 3}" stroke="{c["line"]}"/>' for x in PANELS]
        y += 36
    height = y - 30
    style = ('text{font:12px -apple-system,BlinkMacSystemFont,"Segoe UI","Noto Sans","Hiragino Sans","Yu Gothic UI","Noto Sans CJK JP",Helvetica,Arial,sans-serif}'
             f'.t{{fill:{c["text"]}}}.q{{fill:{c["quiet"]}}}.b{{font-weight:600}}')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" viewBox="0 0 {WIDTH} {height}" role="img">\n'
            f'<title>{escape(TITLES[language])}</title>\n<style>{style}</style>\n' + "\n".join(out) + "\n</svg>\n")


for language in TITLES:
    for theme, colors in THEMES.items():
        (OUT / f"performance{language}{theme}.svg").write_text(chart(language, colors), encoding="utf-8", newline="\n")
