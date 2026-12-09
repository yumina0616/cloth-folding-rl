"""PPO v7 figures: per-round progress and the 100-episode BC v5 vs PPO comparison.

    python3 report/plot_ppo_v7.py report
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = "/home/hambee/cloth-folding-rl/runs/learning"
RUN = f"{ROOT}/ppo_bc_v5_v7"
CMP = f"{ROOT}/cmp_v7_s2000x100"
OUT = sys.argv[1] if len(sys.argv) > 1 else "report"
os.makedirs(OUT, exist_ok=True)

for name in ["NanumSquare_ac", "Noto Sans CJK KR", "Noto Sans CJK TC"]:
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams.update({
    "axes.unicode_minus": False, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    "axes.edgecolor": "#c3c2b7", "axes.labelcolor": "#52514e", "xtick.color": "#52514e",
    "ytick.color": "#52514e", "text.color": "#0b0b0b", "font.size": 11,
})
INK2 = "#52514e"; GRID = "#e6e5e0"; SURF = "#fcfcfb"
BLUE = "#2a78d6"; ORANGE = "#eb6834"; GRAY = "#a9a8a1"


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


# ---------- 1. 라운드별 진행 ----------
rs = [json.load(open(f)) for f in sorted(glob.glob(f"{RUN}/round_*/report.json"))]
x = [r["round"] for r in rs]
fresh = []
for r in rs:
    eps = [e for e in r["episodes"] if not e.get("replay")]
    fresh.append(100 * sum(e["metrics"]["success"] for e in eps) / len(eps))
upd = [r["actor_updated"] for r in rs]
ev = [(r["round"], r["eval"]) for r in rs if "eval" in r]

fig, ax = plt.subplots(figsize=(9, 4.8))
style(ax)
ax.plot(x, fresh, color=BLUE, lw=2, zorder=3, label="학습 rollout (새 seed 18~24판, 확률적 행동)")
ax.scatter([a for a, u in zip(x, upd) if u], [b for b, u in zip(fresh, upd) if u],
           s=36, color=BLUE, edgecolor=SURF, lw=1.5, zorder=4)
ax.scatter([a for a, u in zip(x, upd) if not u], [b for b, u in zip(fresh, upd) if not u],
           s=36, facecolor=SURF, edgecolor=BLUE, lw=1.5, zorder=4)
ex = [a for a, _ in ev]
ey = [100 * e["success_rate"] for _, e in ev]
lo = [100 * (e["success_rate"] - e["success_ci95"][0]) for _, e in ev]
hi = [100 * (e["success_ci95"][1] - e["success_rate"]) for _, e in ev]
ax.errorbar(ex, ey, yerr=[lo, hi], fmt="D", color=ORANGE, ms=8, mec=SURF, mew=1.5,
            ecolor=ORANGE, elinewidth=1.2, capsize=4, zorder=5,
            label="주기 평가 (seed 1000~1049 50판, 결정적, 95% 구간)")
for a, b, (_, e) in zip(ex, ey, ev):
    near_line = abs(fresh[x.index(a)] - b) < 6  # move the label off the rollout line
    ax.text(a + 0.25, b - 8 if near_line else b + 1.5, f"{e['success_count']}/50", fontsize=9, color=INK2)
best = max(ev, key=lambda t: (t[1]["success_count"], -t[1]["mean_corner_distance_m"]))
ax.annotate("best", xy=(best[0], 100 * best[1]["success_rate"]), xytext=(best[0] - 1.6, 96),
            fontsize=9, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.set_xlim(0.5, 20.8); ax.set_ylim(0, 104)
ax.set_xticks(range(1, 21))
ax.set_xlabel("라운드 (라운드당 24판: 새 seed 18 + 실패 조건 재사용 6, 1라운드는 새 seed 24)")
ax.set_ylabel("성공률 (%)")
ax.set_title("PPO v7 라운드별 성공률", loc="left", fontsize=13, pad=12)
ax.legend(loc="upper left", bbox_to_anchor=(0, -0.16), ncol=1, frameon=False, fontsize=9.5)
fig.text(0.01, 0.005, "빈 원 = critic만 학습(정책은 BC v5 그대로), 채운 원 = 정책 갱신 라운드",
         fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(f"{OUT}/ppo_v7_by_round.png", dpi=200)
plt.close(fig)

# ---------- 2. 100판 비교 ----------
models = [("BC v5", f"{CMP}/bc_v5", GRAY), ("PPO v7 best\n(12라운드)", f"{CMP}/ppo_v7_best", BLUE)]
sums = [json.load(open(p + "/summary.json")) for _, p, _ in models]
metrics = [("success_rate", "성공률 (%)", 100, 100), ("slip_rate", "미끄러짐 (%)", 100, 20),
           ("drop_rate", "떨어짐 (%)", 100, 20), ("mean_corner_distance_m", "평균 모서리 거리 (mm)", 1000, 40)]
fig, axes = plt.subplots(1, 4, figsize=(11, 3.9))
for ax, (key, title, k, ymax) in zip(axes, metrics):
    style(ax)
    vals = [s[key] * k for s in sums]
    xs = range(len(models))
    ax.bar(xs, vals, width=0.6, color=[c for *_, c in models], edgecolor=SURF, lw=2)
    if key == "success_rate":
        lo = [v - 100 * s["success_ci95"][0] for v, s in zip(vals, sums)]
        hi = [100 * s["success_ci95"][1] - v for v, s in zip(vals, sums)]
        ax.errorbar(list(xs), vals, yerr=[lo, hi], fmt="none", ecolor="#0b0b0b",
                    elinewidth=1, capsize=4)
    for xx, v, s in zip(xs, vals, sums):
        txt = f"{s['success_count']}/100" if key == "success_rate" else f"{v:.0f}" if k == 100 else f"{v:.1f}"
        y = (100 * s["success_ci95"][1] if key == "success_rate" else v) + ymax * 0.02
        ax.text(xx, y, txt, ha="center", va="bottom", fontsize=9.5)
    ax.set_xticks(list(xs)); ax.set_xticklabels([l for l, *_ in models], fontsize=9)
    ax.set_ylim(0, ymax * 1.15)
    ax.set_title(title, loc="left", fontsize=11)
fig.suptitle("같은 조건 100판 비교 (seed 2000~2099, 결정적 행동, 다시 집기 1회)", x=0.01, ha="left", fontsize=13)
fig.text(0.01, 0.01, "성공률 막대의 선 = 95% 신뢰구간. 같은 seed 짝 비교: BC만 성공 15판, PPO만 성공 21판, McNemar p = 0.41",
         fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 0.94))
fig.savefig(f"{OUT}/ppo_v7_compare_100.png", dpi=200)
plt.close(fig)
print("ok")
