"""Render evaluation CSVs as PNG figures and a self-contained HTML report."""
import argparse
import base64
import csv
import html
import json
from pathlib import Path
import numpy as np
from .core import BAY, DT, obstacles
from .artifacts import write_json


def read_rows(path):
    with Path(path).open(newline="", encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"{path}: empty results")
    return rows


def is_true(value):
    if str(value).lower() not in ("true", "false", "1", "0"):
        raise ValueError(f"invalid boolean outcome: {value}")
    return str(value).lower() in ("true", "1")


def guided_summary(rows):
    """Summarize every attempt, including timeouts and contacts."""
    if not rows:
        raise ValueError("An evaluation set cannot be empty")
    if len({int(row["seed"]) for row in rows}) != len(rows):
        raise ValueError("Repeated scenario seed")
    errors = np.array([float(row["center_error_m"]) for row in rows])
    if not np.isfinite(errors).all() or np.any(errors < 0):
        raise ValueError("Invalid center error")
    episodes = len(rows)
    outcomes = {name: sum(is_true(row[name]) for row in rows)
                for name in ("success", "collision", "timeout")}
    for row in rows:
        if sum(is_true(row[key]) for key in outcomes) != 1:
            raise ValueError(f"Invalid outcome for seed {row['seed']}")
        if not 0 < int(row["visual_calls"]) <= int(row["steps"]):
            raise ValueError(f"Invalid visual call count for seed {row['seed']}")
    steps = sum(int(row["steps"]) for row in rows)
    calls = sum(int(row["visual_calls"]) for row in rows)
    return {
        "episodes": episodes,
        **outcomes,
        "success_percent": round(100 * outcomes["success"] / episodes, 2),
        "mean_center_error_m": round(float(errors.mean()), 6),
        "p95_center_error_m": round(float(np.percentile(errors, 95)), 6),
        "max_center_error_m": round(float(errors.max()), 6),
        "mean_heading_deg": round(float(np.mean([float(row["heading_deg"]) for row in rows])), 6),
        "mean_steps": round(steps / episodes, 6),
        "mean_seconds": round(steps * DT / episodes, 4),
        "control_steps": steps,
        "visual_calls": calls,
        "mean_visual_calls": round(calls / episodes, 3),
        "brake_held_at_end": sum(is_true(row["parking_stop"]) for row in rows),
        "safety_brakes": sum(int(row["safety_brakes"]) for row in rows),
        "safety_slowdowns": sum(int(row["safety_slowdowns"]) for row in rows),
    }


def profile_table(profiles):
    if not profiles:
        return ""
    table = "".join(
        f"<tr><td>{html.escape(name)}</td><td>{s['success']}/{s['episodes']}</td>"
        f"<td>{s['collision']}</td><td>{s['brake_held_at_end']}/{s['episodes']}</td>"
        f"<td>{100*s['mean_center_error_m']:.2f}</td><td>{100*s['p95_center_error_m']:.2f}</td>"
        f"<td>{s['mean_visual_calls']:.1f}</td><td>{s['mean_seconds']:.2f}</td></tr>"
        for name, s in profiles.items()
    )
    return (
        '<h2>Guided parking by scenario</h2><div style="overflow-x:auto"><table>'
        "<tr><th>Profile</th><th>Parked</th><th>Collisions</th><th>Brake held at end</th>"
        "<th>Mean error (cm)</th><th>95th percentile (cm)</th><th>Mean visual calls</th>"
        f"<th>Mean simulated time (s)</th></tr>{table}</table></div>"
        "<p>Errors measure the vehicle center relative to the prescribed target. "
        "The count of visual predictions excludes the initial compilation call.</p>"
    )


def build_report(folder, output=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    folder = Path(folder)
    output = Path(output) if output else folder/"report"
    rows = read_rows(folder/"evaluation.csv")
    groups = {name:[r for r in rows if r["policy"]==name] for name in dict.fromkeys(r["policy"] for r in rows)}
    summary = {}
    for name, group in groups.items():
        if len({r["seed"] for r in group}) != len(group):
            raise ValueError(f"duplicate evaluation seeds for {name}")
        summary[name] = {"episodes":len(group), **{key:sum(is_true(r[key]) for r in group) for key in ("success","collision","timeout")},
                         **{key:float(np.mean([float(r[key]) for r in group])) for key in ("center_error_m","heading_deg","steps")}}
    output.mkdir(parents=True, exist_ok=True)
    images = []
    def save(fig, name):
        path = output/name
        fig.savefig(path, dpi=150)
        plt.close(fig)
        images.append(path)
    names = list(groups)
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for offset, key, label, color in ((-.24,"success","Success","#207b66"),(0,"collision","Collision","#c64b47"),(.24,"timeout","Timeout","#c59226")):
        values = [100*summary[n][key]/summary[n]["episodes"] for n in names]
        bars=axes[0].bar(x+offset,values,width=.24,label=label,color=color)
        axes[0].bar_label(bars,fmt="%.0f%%",fontsize=8,padding=2)
    axes[0].set(xticks=x,xticklabels=names,ylim=(0,125),ylabel="% of episodes",title="Outcomes across all episodes")
    axes[0].legend(loc="upper center",fontsize=8,ncol=3)
    for ax, key, title in ((axes[1],"center_error_m","Final center error (m)"),(axes[2],"heading_deg","Final heading error (°)")):
        ax.bar(x,[summary[n][key] for n in names],color="#356caa")
        ax.set(xticks=x,xticklabels=names,title=title)
        ax.grid(axis="y",alpha=.2)
    save(fig,"metrics.png")
    trace_path=folder/"first_episode_trace.csv"
    if trace_path.exists():
        trace=read_rows(trace_path)
        fig,axes=plt.subplots(1,3,figsize=(14,5),constrained_layout=True)
        axes[0].add_patch(Polygon(BAY,fill=False,edgecolor="#207b66",linewidth=2))
        for poly in obstacles(): axes[0].add_patch(Polygon(poly,color="grey",alpha=.3))
        for name in dict.fromkeys(r["policy"] for r in trace):
            group=[r for r in trace if r["policy"]==name]
            px=[float(group[0]["x_before"])]+[float(r["x_after"]) for r in group]
            py=[float(group[0]["y_before"])]+[float(r["y_after"]) for r in group]
            axes[0].plot(px,py,label=name)
            axes[0].scatter(px[-1],py[-1],marker="x",s=65)
            seconds=np.array([int(r["step"]) for r in group])*DT
            for ax,key in ((axes[1],"applied_steer"),(axes[2],"applied_speed")):
                ax.plot(seconds,[float(r[key]) for r in group],label=name)
        axes[0].set(title="First episode · rear axle",xlabel="x (m)",ylabel="y (m)")
        axes[0].axis("equal")
        for ax,title in ((axes[1],"Applied steering"),(axes[2],"Applied target speed")):
            ax.set(title=title,xlabel="Simulated time (s)",ylabel="Normalized command",ylim=(-1.05,1.05))
        for ax in axes: ax.legend(); ax.grid(alpha=.2)
        save(fig,"trajectory.png")
    paired = None
    if "nominal" in groups and "residual" in groups:
        a={r["seed"]:is_true(r["success"]) for r in groups["nominal"]}
        b={r["seed"]:is_true(r["success"]) for r in groups["residual"]}
        if a.keys()!=b.keys(): raise ValueError("nominal and residual evaluation seeds do not match")
        paired={"both_success":sum(a[s] and b[s] for s in a),"nominal_only":sum(a[s] and not b[s] for s in a),
                "residual_only":sum(not a[s] and b[s] for s in a),"both_fail":sum(not a[s] and not b[s] for s in a)}
    profiles = {}
    if "guided_sac" in groups and "profile" in rows[0]:
        guided = groups["guided_sac"]
        for name in dict.fromkeys(row["profile"] for row in guided):
            profiles[name] = guided_summary([row for row in guided if row["profile"] == name])
    write_json(output/"summary.json",{"policies":summary,"paired":paired,"profiles":profiles})
    comparison = ("<h2>Paired comparison</h2><pre>" + html.escape(json.dumps(paired,indent=2)) +
                  "</pre>") if paired else ""
    table="".join(f"<tr><td>{html.escape(n)}</td><td>{s['success']}/{s['episodes']}</td><td>{s['collision']}/{s['episodes']}</td><td>{s['timeout']}/{s['episodes']}</td><td>{s['center_error_m']:.3f}</td><td>{s['heading_deg']:.3f}</td></tr>" for n,s in summary.items())
    pictures="".join(f'<img alt="{p.stem}" src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}">' for p in images)
    metadata_path=folder/"evaluation_metadata.json"
    metadata=json.loads(metadata_path.read_text(encoding="utf8")) if metadata_path.exists() else {"source":"Historical results without metadata."}
    content=f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>ReversePark VLA results</title>
<style>body{{font:16px system-ui;max-width:1200px;margin:40px auto;padding:0 20px;color:#1c2938}}table{{border-collapse:collapse;width:100%}}th,td{{padding:12px;text-align:left;border-bottom:1px solid #ddd}}img{{width:100%;margin:24px 0}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f8;padding:16px}}h1{{color:#234d78}}</style>
<h1>ReversePark VLA results</h1><p>Source: {html.escape(str(folder.resolve()))}. Errors include failures and timeouts.</p>
<table><tr><th>Policy</th><th>Successes</th><th>Collisions</th><th>Timeouts</th><th>Center (m)</th><th>Heading (°)</th></tr>{table}</table>
{pictures}<p>The trajectory shows the first episode. Gray rectangles show CPU benchmark geometry. CARLA vehicle dimensions can differ.</p>
{profile_table(profiles)}{comparison}
<details><summary>Provenance and configuration</summary><pre>{html.escape(json.dumps(metadata,indent=2,ensure_ascii=False))}</pre></details></html>'''
    (output/"index.html").write_text(content,encoding="utf8")
    return output/"index.html"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    print(build_report(args.run,args.out).resolve())


if __name__=="__main__":
    main()
