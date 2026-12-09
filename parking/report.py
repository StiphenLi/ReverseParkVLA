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
    for offset, key, label, color in ((-.24,"success","Réussite","#207b66"),(0,"collision","Collision","#c64b47"),(.24,"timeout","Expiration","#c59226")):
        values = [100*summary[n][key]/summary[n]["episodes"] for n in names]
        bars=axes[0].bar(x+offset,values,width=.24,label=label,color=color)
        axes[0].bar_label(bars,fmt="%.0f%%",fontsize=8,padding=2)
    axes[0].set(xticks=x,xticklabels=names,ylim=(0,125),ylabel="% des épisodes",title="Issues (tous les épisodes)")
    axes[0].legend(loc="upper center",fontsize=8,ncol=3)
    for ax, key, title in ((axes[1],"center_error_m","Erreur finale du centre (m)"),(axes[2],"heading_deg","Erreur finale de cap (°)")):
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
        axes[0].set(title="Premier épisode · essieu arrière",xlabel="x (m)",ylabel="y (m)")
        axes[0].axis("equal")
        for ax,title in ((axes[1],"Braquage appliqué"),(axes[2],"Vitesse cible appliquée")):
            ax.set(title=title,xlabel="Temps simulé (s)",ylabel="Commande normalisée",ylim=(-1.05,1.05))
        for ax in axes: ax.legend(); ax.grid(alpha=.2)
        save(fig,"trajectory.png")
    paired = None
    if "nominal" in groups and "residual" in groups:
        a={r["seed"]:is_true(r["success"]) for r in groups["nominal"]}
        b={r["seed"]:is_true(r["success"]) for r in groups["residual"]}
        if a.keys()!=b.keys(): raise ValueError("nominal and residual evaluation seeds do not match")
        paired={"both_success":sum(a[s] and b[s] for s in a),"nominal_only":sum(a[s] and not b[s] for s in a),
                "residual_only":sum(not a[s] and b[s] for s in a),"both_fail":sum(not a[s] and not b[s] for s in a)}
    write_json(output/"summary.json",{"policies":summary,"paired":paired})
    table="".join(f"<tr><td>{html.escape(n)}</td><td>{s['success']}/{s['episodes']}</td><td>{s['collision']}/{s['episodes']}</td><td>{s['timeout']}/{s['episodes']}</td><td>{s['center_error_m']:.3f}</td><td>{s['heading_deg']:.3f}</td></tr>" for n,s in summary.items())
    pictures="".join(f'<img alt="{p.stem}" src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}">' for p in images)
    metadata_path=folder/"evaluation_metadata.json"
    metadata=json.loads(metadata_path.read_text(encoding="utf8")) if metadata_path.exists() else {"source":"Résultats historiques ; métadonnées non fournies."}
    content=f'''<!doctype html><html lang="fr"><meta charset="utf-8"><title>Résultats de stationnement</title>
<style>body{{font:16px system-ui;max-width:1200px;margin:40px auto;padding:0 20px;color:#1c2938}}table{{border-collapse:collapse;width:100%}}th,td{{padding:12px;text-align:left;border-bottom:1px solid #ddd}}img{{width:100%;margin:24px 0}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f8;padding:16px}}h1{{color:#234d78}}</style>
<h1>Résultats de stationnement</h1><p>Source : {html.escape(str(folder.resolve()))}. Les erreurs incluent les échecs et les expirations.</p>
<table><tr><th>Politique</th><th>Réussites</th><th>Collisions</th><th>Expirations</th><th>Centre (m)</th><th>Cap (°)</th></tr>{table}</table>
{pictures}<p>La trajectoire représente le premier épisode ; les rectangles gris illustrent la géométrie du banc CPU. Les dimensions réelles CARLA peuvent différer.</p>
<h2>Comparaison appariée</h2><pre>{html.escape(json.dumps(paired,indent=2,ensure_ascii=False))}</pre>
<details><summary>Provenance et configuration</summary><pre>{html.escape(json.dumps(metadata,indent=2,ensure_ascii=False))}</pre></details></html>'''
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
