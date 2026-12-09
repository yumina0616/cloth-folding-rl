import glob, json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = "/home/hambee/cloth-folding-rl/runs/learning"
OUT = sys.argv[1]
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
INK2 = "#52514e"; GRID = "#e6e5e0"


def rounds(run):
    rs = [json.load(open(f)) for f in sorted(glob.glob(f"{ROOT}/{run}/round_*/report.json"))]
    return rs


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


# ---------- 1. 라운드별 rollout 성공률 ----------
series = [
    ("ppo_bc_v5_run1", "run1 (기본 PPO)", "#eb6834", "s"),
    ("ppo_bc_v5_run2", "run2 (저수준 보수적 설정)", "#2a78d6", "o"),
    ("ppo_bc_v5_bundle", "bundle (+privileged critic)", "#1baf7a", "^"),
]
base = rounds("ppo_baseline_bc_v5")
n = sum(len(r["episodes"]) for r in base)
base_rate = 100 * sum(r["rollout_success_rate"] * len(r["episodes"]) for r in base) / n

fig, ax = plt.subplots(figsize=(9, 4.8))
style(ax)
ax.axhline(base_rate, color=INK2, lw=1.2, ls=(0, (4, 3)))
ax.text(20.6, base_rate, f"BC 기준선 {base_rate:.0f}%\n(갱신 없음, {n}판)", va="center", fontsize=9, color=INK2)
for run, label, color, mk in series:
    rs = rounds(run)
    x = [r["round"] for r in rs]
    y = [100 * r["rollout_success_rate"] for r in rs]
    upd = [r["actor_updated"] for r in rs]
    ax.plot(x, y, color=color, lw=2, label=label, zorder=3)
    ax.scatter([a for a, u in zip(x, upd) if u], [b for b, u in zip(y, upd) if u],
               s=36, color=color, marker=mk, edgecolor="#fcfcfb", lw=1.5, zorder=4)
    ax.scatter([a for a, u in zip(x, upd) if not u], [b for b, u in zip(y, upd) if not u],
               s=36, facecolor="#fcfcfb", edgecolor=color, marker=mk, lw=1.5, zorder=4)
ax.annotate("run1: 5라운드부터 0% (붕괴)", xy=(5, 0), xytext=(6.5, 14), fontsize=9, color=INK2,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.set_xlim(0.5, 20.5); ax.set_ylim(-4, 104)
ax.set_xticks(range(1, 21))
ax.set_xlabel("라운드 (run1·run2: 라운드당 8판, bundle: 12판)")
ax.set_ylabel("학습 중 성공률 (%)")
ax.set_title("PPO 라운드별 성공률 (학습 rollout, 확률적 행동)", loc="left", fontsize=13, pad=12)
leg = ax.legend(loc="upper left", bbox_to_anchor=(0, -0.16), ncol=3, frameon=False, fontsize=9.5)
fig.text(0.01, 0.005, "빈 표시 = critic만 학습한 라운드(정책 그대로), 채운 표시 = 정책 갱신 라운드", fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0.03, 0.9, 1))
fig.savefig(f"{OUT}/ppo_success_by_round.png", dpi=200)
plt.close(fig)

# ---------- 2. 30판 평가 성공률 ----------
evals = [
    ("BC v5\n(PPO 전)", f"{ROOT}/bc_v5_highcf/eval_s1000x30", "#86b6ef"),
    ("run2\n6라운드*", f"{ROOT}/ppo_bc_v5_run2/eval_final_s1000x30", "#5598e7"),
    ("run2\n20라운드", f"{ROOT}/ppo_bc_v5_run2/eval_r20_s1000x30", "#2a78d6"),
]
fig, axes = plt.subplots(1, 3, figsize=(10, 3.8))
metrics = [("success_rate", "성공률 (%)", 100, 100), ("slip_rate", "미끄러짐 비율 (%)", 100, 30),
           ("mean_corner_distance_m", "평균 모서리 거리 (mm)", 1000, 45)]
sums = [json.load(open(p + "/summary.json")) for _, p, _ in evals]
for ax, (key, title, k, ymax) in zip(axes, metrics):
    style(ax)
    vals = [s[key] * k for s in sums]
    xs = range(len(evals))
    ax.bar(xs, vals, width=0.6, color=[c for *_, c in evals], edgecolor="#fcfcfb", lw=2)
    for x, v, s in zip(xs, vals, sums):
        txt = f"{s['success_count']}/30\n{v:.0f}%" if key == "success_rate" else f"{v:.0f}"
        ax.text(x, v + ymax * 0.02, txt, ha="center", va="bottom", fontsize=9.5)
    ax.set_xticks(list(xs)); ax.set_xticklabels([l for l, *_ in evals], fontsize=9)
    ax.set_ylim(0, ymax * (1.25 if key == "success_rate" else 1.15))
    ax.set_title(title, loc="left", fontsize=11)
    if key == "success_rate": ax.set_yticks(range(0, 101, 20))
fig.suptitle("30판 평가 (seed 1000~1029, 결정적 행동)", x=0.01, ha="left", fontsize=13)
fig.text(0.01, 0.01, "* run2 6라운드: 파일 시각으로 추정한 체크포인트", fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 0.95))
fig.savefig(f"{OUT}/ppo_eval_compare.png", dpi=200)
plt.close(fig)
print("ok")
