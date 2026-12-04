import argparse
import os
import re
import subprocess
import time

try:
    from loop import classify

    HAVE_CLASSIFY = True
except Exception:
    HAVE_CLASSIFY = False

    def classify(text: str) -> str:
        return "other"


FAM_TAG = re.compile(r"^\[([^\]]+)\]\s*")
KEEP_CHAIN = re.compile(r"([\d.]+)\s*ms\s*->\s*([\d.]+)\s*ms")
SIM_RE = re.compile(r"sim[:=]\s*([0-9.]+)")
PEAK_RE = re.compile(r"peak[:=]\s*([0-9.]+)\s*MB")
MS_RE = re.compile(r"([\d.]+)\s*ms")


def parse_text(text: str) -> list[dict]:
    recs = []
    for raw in text.splitlines():
            line = raw.strip()
            if not line.startswith("- "):
                continue
            body = line[2:].strip()
            head, _, tail = body.partition(" | ")
            status = head.split(" ", 1)[0]
            if status not in ("KEEP", "DROP"):
                continue
            rest = head[len(status):].strip()
            tail = tail.strip()

            fam = None
            m = FAM_TAG.match(tail)
            if m:
                fam = m.group(1)
                tail = tail[m.end():].strip()
            if fam is None:
                fam = classify(tail or rest) if HAVE_CLASSIFY else "other"

            rec = {
                "status": status,
                "family": fam,
                "summary": tail,
                "before_ms": None,
                "after_ms": None,
                "sim": None,
                "peak_mb": None,
                "note": "",
                "raw": body,
            }
            mc = KEEP_CHAIN.search(rest)
            if mc:
                rec["before_ms"] = float(mc.group(1))
                rec["after_ms"] = float(mc.group(2))
            elif MS_RE.search(rest):
                rec["after_ms"] = float(MS_RE.search(rest).group(1))
            sm = SIM_RE.search(rest)
            if sm:
                rec["sim"] = float(sm.group(1))
            pk = PEAK_RE.search(rest)
            if pk:
                rec["peak_mb"] = float(pk.group(1))
            if status == "DROP":
                note = rest
                if note.startswith("(") and note.endswith(")"):
                    note = note[1:-1]
                rec["note"] = note
            rec["idx"] = len(recs) + 1
            recs.append(rec)
    return recs


def parse_history(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return parse_text(f.read())


def git(args: list[str]) -> str | None:
    try:
        p = subprocess.run(
            ["git", *args], capture_output=True, text=True, timeout=20
        )
        return p.stdout if p.returncode == 0 else None
    except Exception:
        return None


FAM_KEY = re.compile(r'^\s{4}"([a-z0-9][a-z0-9-]*)":\s*\($', re.M)
FUNC_DEF = re.compile(r"^def ([a-zA-Z_]\w*)\(", re.M)
KNOB_RE = re.compile(
    r'"(temperature|top_p|presence_penalty|max_tokens|reasoning_budget_tokens)'
    r'"\s*:\s*([0-9.]+)'
)
MAXSTEPS_RE = re.compile(r'MAX_STEPS\s*=\s*int\(os\.getenv\("MAX_STEPS",\s*"(\d+)"\)')
MARKERS = [
    ("探索島アーカイブ(ISLANDS)", "ISLANDS = {"),
    ("fam 分類関数 classify()", "def classify("),
    ("未探索島を強制(MANDATORY)", "MANDATORY"),
    ("案の重複・novelty 差し戻し", "SequenceMatcher"),
    ("2段階 相位/振幅 診断", "PHASE-SIGN"),
    ("FATAL 早期判定", "FATAL total"),
    ("島 tally のプロンプト注入", "Island archive"),
]


def loop_features(text: str) -> tuple[set, set]:
    return set(FAM_KEY.findall(text)), set(FUNC_DEF.findall(text))


def knob_changes(before: str, after: str) -> list[str]:
    def collect(text: str) -> dict:
        d: dict[str, list[str]] = {}
        for k, v in KNOB_RE.findall(text):
            d.setdefault(k, [])
            if v not in d[k]:
                d[k].append(v)
        return {k: sorted(vs) for k, vs in d.items()}

    b, a = collect(before), collect(after)
    out = []
    for k in sorted(set(b) | set(a)):
        if b.get(k) != a.get(k):
            out.append(
                f"{k}: {', '.join(b.get(k, [])) or '—'} → "
                f"{', '.join(a.get(k, [])) or '—'}"
            )
    mb, ma = MAXSTEPS_RE.search(before), MAXSTEPS_RE.search(after)

    def ms_desc(text: str, m) -> str:
        if m:
            return f"env{m.group(1)}"
        return "定数" if "MAX_STEPS =" in text else "—"

    bv, av = ms_desc(before, mb), ms_desc(after, ma)
    if bv != av:
        out.append(f"MAX_STEPS: {bv} → {av}")
    return out


def marker_changes(before: str, after: str) -> tuple[list[str], list[str]]:
    added, removed = [], []
    for name, pat in MARKERS:
        b, a = pat in before, pat in after
        if a and not b:
            added.append(name)
        if b and not a:
            removed.append(name)
    return added, removed


def read_meta_timeline() -> list[dict]:
    out = git(
        [
            "log",
            "--all",
            "--format=%H%x1f%ad%x1f%s",
            "--date=format:%Y-%m-%d %H:%M",
        ]
    )
    if not out:
        return []

    ck: dict[int, tuple[str, str]] = {}
    ev: dict[int, tuple[str, str]] = {}
    for line in out.splitlines():
        parts = line.split("\x1f")
        if len(parts) != 3:
            continue
        sha, date, subject = parts
        m = re.fullmatch(r"checkpoint gen (\d+)", subject)
        if m:
            ck[int(m.group(1))] = (sha, date)
        m = re.fullmatch(r"evolve gen (\d+): upgraded loop\.py", subject)
        if m:
            ev[int(m.group(1))] = (sha, date)

    timeline = []
    prev_count = 0
    for g in sorted(set(ck) | set(ev)):
        base_sha, date = ck.get(g) or ev.get(g)
        entry = {
            "gen": g,
            "date": date,
            "upgraded": g in ev,
            "accepted": None,
            "new_experiments": None,
            "best_ms": None,
            "loop_add": None,
            "loop_del": None,
            "fam_added": [],
            "fam_removed": [],
            "funcs_added": [],
            "funcs_removed": [],
            "knobs": [],
            "markers_added": [],
            "markers_removed": [],
        }
        hist = git(["show", f"{base_sha}:reports/history.md"])
        if hist is not None:
            count = len([l for l in hist.splitlines() if l.startswith("- ")])
            entry["new_experiments"] = count - prev_count
            prev_count = count
            keeps = [r for r in parse_text(hist) if r["status"] == "KEEP"]
            if keeps and keeps[-1]["after_ms"]:
                entry["best_ms"] = keeps[-1]["after_ms"]
        if g in ev:
            evo_sha = ev[g][0]
            entry["accepted"] = True
            numstat = git(
                ["diff", "--numstat", f"{base_sha}..{evo_sha}", "--", "loop.py"]
            )
            if numstat:
                add = dele = 0
                for l in numstat.splitlines():
                    cols = l.split("\t")
                    if len(cols) >= 2:
                        add += int(cols[0]) if cols[0].isdigit() else 0
                        dele += int(cols[1]) if cols[1].isdigit() else 0
                entry["loop_add"], entry["loop_del"] = add, dele
            before_txt = git(["show", f"{base_sha}:loop.py"])
            after_txt = git(["show", f"{evo_sha}:loop.py"])
            if before_txt is not None and after_txt is not None:
                bf, bfu = loop_features(before_txt)
                af, afu = loop_features(after_txt)
                entry["fam_added"] = sorted(af - bf)
                entry["fam_removed"] = sorted(bf - af)
                entry["funcs_added"] = sorted(afu - bfu)
                entry["funcs_removed"] = sorted(bfu - afu)
                entry["knobs"] = knob_changes(before_txt, after_txt)
                ma, mr = marker_changes(before_txt, after_txt)
                entry["markers_added"] = ma
                entry["markers_removed"] = mr
        timeline.append(entry)
    return timeline


def categorize(note: str) -> str:
    n = note.lower()
    if "timeout" in n:
        return "timeout"
    if "near-miss" in n:
        return "near-miss"
    if "accuracy" in n:
        return "accuracy"
    if "identical" in n or "empty" in n or "missing" in n:
        return "review-gate"
    if "error" in n:
        return "runtime-error"
    if re.search(r"sim[:=]\s*[0-9.]+", n):
        return "too-slow"
    return "other"


def summarize(recs: list[dict]) -> dict:
    fams: dict[str, dict] = {}
    reasons: dict[str, int] = {}
    for r in recs:
        d = fams.setdefault(
            r["family"],
            {"attempts": 0, "keeps": 0, "best_after": None, "best_sim": None},
        )
        d["attempts"] += 1
        if r["status"] == "KEEP":
            d["keeps"] += 1
            if r["after_ms"] is not None and (
                d["best_after"] is None or r["after_ms"] < d["best_after"]
            ):
                d["best_after"] = r["after_ms"]
            if r["sim"] is not None and (
                d["best_sim"] is None or r["sim"] > d["best_sim"]
            ):
                d["best_sim"] = r["sim"]
        else:
            reasons[categorize(r["note"])] = reasons.get(categorize(r["note"]), 0) + 1

    keeps = [r for r in recs if r["status"] == "KEEP"]
    baseline = keeps[0]["before_ms"] if keeps and keeps[0]["before_ms"] else None
    best = keeps[-1]["after_ms"] if keeps and keeps[-1]["after_ms"] else None
    speedup = round(baseline / best, 1) if baseline and best else None

    return {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total": len(recs),
        "keeps": len(keeps),
        "drops": len(recs) - len(keeps),
        "baseline_ms": baseline,
        "best_ms": best,
        "speedup_x": speedup,
        "families": fams,
        "drop_reasons": reasons,
        "champion_chain": [
            {
                "from_ms": k["before_ms"],
                "to_ms": k["after_ms"],
                "sim": k["sim"],
                "peak_mb": k["peak_mb"],
                "family": k["family"],
                "summary": k["summary"],
            }
            for k in keeps
        ],
    }


def fmt(x, unit=""):
    return "—" if x is None else f"{x}{unit}"


def to_markdown(recs, agg, data_file, meta) -> str:
    L = []
    L.append("# 3D点群ホログラフィー 探索レポート")
    L.append("")
    L.append(f"- 生成日時: {agg['generated_at']}")
    L.append(f"- 元データ: `{data_file}`")
    if agg["baseline_ms"] and agg["best_ms"]:
        L.append(
            f"- 結果: **{agg['baseline_ms']}ms → {agg['best_ms']}ms** "
            f"(高速化 **{agg['speedup_x']}×**)"
        )
    L.append(
        f"- 実験数: {agg['total']} (KEEP {agg['keeps']} / DROP {agg['drops']})"
    )
    L.append("")

    L.append("## メタ進化過程（loop.py 探索戦略の進化）")
    L.append("")
    if meta:
        L.append(
            "| 世代 | 日時 | 戦略UP | loop.py 変更(+/-) | この世代の実験 | 世代末 best |"
        )
        L.append("|------|------|--------|-------------------|----------------|-------------|")
        for e in meta:
            diff = (
                f"+{e['loop_add']}/-{e['loop_del']}"
                if e["loop_add"] is not None
                else "—"
            )
            up = "✅" if e["upgraded"] else "—"
            L.append(
                f"| gen {e['gen']} | {e['date']} | {up} | {diff} | "
                f"{fmt(e['new_experiments'])} | {fmt(e['best_ms'], 'ms')} |"
            )
        for e in meta:
            if not e["upgraded"]:
                continue
            L.append("")
            L.append(f"**gen {e['gen']} — 戦略アップグレードの実施内容**")
            facts = []
            if e["fam_added"]:
                facts.append("探索島 追加: " + ", ".join(f"`{x}`" for x in e["fam_added"]))
            if e["fam_removed"]:
                facts.append("探索島 削除: " + ", ".join(f"`{x}`" for x in e["fam_removed"]))
            if e["funcs_added"]:
                facts.append("関数 追加: " + ", ".join(f"`{x}`" for x in e["funcs_added"]))
            if e["funcs_removed"]:
                facts.append("関数 削除: " + ", ".join(f"`{x}`" for x in e["funcs_removed"]))
            for f in facts:
                L.append(f"- {f}")
            if e["markers_added"]:
                L.append("- 追加した機構: " + "、".join(e["markers_added"]))
            if e["markers_removed"]:
                L.append("- 削除した機構: " + "、".join(e["markers_removed"]))
            if e["knobs"]:
                L.append("- 設定値の調整: " + "；".join(e["knobs"]))
            if not facts and not e["markers_added"] and not e["markers_removed"] and not e["knobs"]:
                L.append("- (設定値・ロジックの微調整のみ)")
        ups = sum(1 for e in meta if e["upgraded"])
        L.append("")
        L.append(
            f"- メタ世代: {len(meta)}（うち戦略アップグレード採用 {ups}）"
        )
        committed = sum(
            e["new_experiments"] for e in meta if e["new_experiments"] is not None
        )
        if agg["total"] > committed:
            L.append(
                f"- 注: 最後の checkpoint 以降に {agg['total'] - committed} 件の実験が"
                " 追加されています（未コミット分）"
            )
        L.append(
            "- 注: 各世代は `evolve.py` が inner loop を実行→`checkpoint gen N` で保存"
            "→`opencode run` で `loop.py` を改良→`evolve gen N` でコミット、という手順。"
            "失敗時は `git reset --hard` でロールバックされる。"
        )
    else:
        L.append(
            "git 上にメタ進化コミット(`checkpoint gen N` / `evolve gen N`)が見つかりません。"
            "（`evolve.py` を実行すると記録されます）"
        )
    L.append("")

    L.append("## 現在の champion（採用された改善の連鎖）")
    L.append("")
    if agg["champion_chain"]:
        L.append("| # | 改善 | before → after | sim | peak | 方式 |")
        L.append("|---|------|----------------|-----|------|------|")
        for i, k in enumerate(agg["champion_chain"], 1):
            imp = ""
            if k["from_ms"] and k["to_ms"]:
                imp = f"{k['from_ms'] / k['to_ms']:.1f}×"
            name = (k["summary"][:60] + "…") if len(k["summary"]) > 60 else k["summary"]
            L.append(
                f"| {i} | {imp or '—'} | {fmt(k['from_ms'])} → "
                f"{fmt(k['to_ms'], 'ms')} | {fmt(k['sim'])} | "
                f"{fmt(k['peak_mb'], 'MB')} | `{k['family']}` {name} |"
            )
    else:
        L.append("採用された改善はまだありません。")
    L.append("")

    L.append("## 探索島(family)別 統計")
    L.append("")
    L.append("| family | 試行 | 採用 | 成功率 | 最良 after | 最高 sim |")
    L.append("|--------|------|------|--------|------------|----------|")
    for fam, d in sorted(agg["families"].items(), key=lambda kv: (-kv[1]["attempts"], kv[0])):
        rate = f"{100 * d['keeps'] / d['attempts']:.0f}%" if d["attempts"] else "—"
        L.append(
            f"| `{fam}` | {d['attempts']} | {d['keeps']} | {rate} | "
            f"{fmt(d['best_after'], 'ms')} | {fmt(d['best_sim'])} |"
        )
    L.append("")

    if agg["drop_reasons"]:
        L.append("## 採用されなかった理由の内訳")
        L.append("")
        for reason, c in sorted(agg["drop_reasons"].items(), key=lambda kv: -kv[1]):
            L.append(f"- {reason}: {c}")
        L.append("")

    L.append("## 全実験ログ")
    L.append("")
    L.append("| # | 判定 | family | 結果 | sim | peak | 備考 |")
    L.append("|---|------|--------|------|-----|------|------|")
    for r in recs:
        result = f"{fmt(r['after_ms'], 'ms')}"
        if r["status"] == "KEEP" and r["before_ms"]:
            result = f"{r['before_ms']}→{fmt(r['after_ms'], 'ms')}"
        note = r["note"] if r["note"] else (
            (r["summary"][:70] + "…") if len(r["summary"]) > 70 else r["summary"]
        )
        note = note.replace("|", "\\|").replace("\n", " ")
        mark = "✅" if r["status"] == "KEEP" else "❌"
        L.append(
            f"| {r['idx']} | {mark} {r['status']} | `{r['family']}` | {result} | "
            f"{fmt(r['sim'])} | {fmt(r['peak_mb'], 'MB')} | {note} |"
        )
    L.append("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description="reports/history.md から探索結果レポートを生成する")
    ap.add_argument("--history", default="reports/history.md", help="読み込む履歴ファイル")
    ap.add_argument("--out", default="reports/report.md", help="出力する Markdown ファイル")
    args = ap.parse_args()

    if not os.path.exists(args.history):
        raise SystemExit(f"history file not found: {args.history}")

    recs = parse_history(args.history)
    agg = summarize(recs)
    meta = read_meta_timeline()

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(to_markdown(recs, agg, args.history, meta))

    print(f"report -> {args.out}")
    if agg["baseline_ms"] and agg["best_ms"]:
        print(
            f"  best: {agg['baseline_ms']}ms -> {agg['best_ms']}ms "
            f"({agg['speedup_x']}x), {agg['keeps']}/{agg['total']} kept"
        )


if __name__ == "__main__":
    main()
