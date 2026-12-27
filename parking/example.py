"""Export three synchronized camera observations and a measured trajectory from one CARLA rollout."""

import numpy as np

from .artifacts import write_json
from .core import BAY, DT, TARGET_CENTER
from .visual_data import CAMERAS


class Rollout:
    def __init__(self, core):
        self.obstacles = [core.actor_rectangle(actor) for actor in core.parked]
        self.frames = []
        self.centers = []
        self.bodies = []
        self.record(core)

    def record(self, core):
        # The backend replaces all four RGB arrays after each synchronous tick.
        self.frames.append((core.frame, core.images()))
        self.bodies.append(core.actor_rectangle(core.ego))
        self.centers.append(self.bodies[-1].mean(axis=0))

    def render(self, folder, result):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Polygon

        end = len(self.frames) - 1
        indices = [0, end // 2, end]
        colors = ["#3361ba", "#9c5200", "#007663"]
        fig, axes = plt.subplots(3, 4, figsize=(10, 7.6))
        fig.subplots_adjust(left=0.102, right=0.995, top=0.946, bottom=0.012, wspace=0.022, hspace=0.025)
        for row, i in enumerate(indices):
            _, views = self.frames[i]
            for col, (name, view) in enumerate(zip(CAMERAS, views, strict=True)):
                ax = axes[row, col]
                ax.imshow(view, interpolation="nearest")
                ax.set(xticks=[], yticks=[])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if row == 0:
                    ax.set_title(name.capitalize(), color="#142939", weight="bold", pad=9)
                if col == 0:
                    ax.set_ylabel(
                        f"{i*DT:.1f} s",
                        rotation=0,
                        labelpad=32,
                        va="center",
                        color=colors[row],
                        weight="bold",
                        fontsize=12,
                    )
        fig.savefig(folder / "cameras.png", dpi=120)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8.4, 5.6), layout="constrained")
        ax.set_aspect("equal", adjustable="box")
        ax.set_facecolor("#f3f6f8")
        ax.grid(True, alpha=0.22)
        ax.set_axisbelow(True)
        ax.add_patch(Polygon(BAY, fill=False, ls="--", lw=1.8, edgecolor=colors[2]))
        for obstacle in self.obstacles:
            ax.add_patch(Polygon(obstacle, facecolor="#b9c4cc", edgecolor="#8194a2"))
        centers = np.array(self.centers)
        ax.plot(*centers.T, color="#142939", lw=2.3)
        for i, color in zip(indices, colors, strict=True):
            ax.add_patch(
                Polygon(
                    self.bodies[i],
                    facecolor=color + "29",
                    edgecolor=color,
                    lw=1.8,
                    label=f"{i*DT:.1f} s",
                )
            )
            ax.scatter(*centers[i], color=color, edgecolor="white", s=70, zorder=4)
        ax.scatter(*TARGET_CENTER, marker="+", c="#122434", s=140, zorder=5, label="Target")
        ax.margins(0.07)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, title="Vehicle pose")
        ax.set(xlabel="x (m)", ylabel="y (m)")
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.savefig(folder / "trajectory.png", dpi=150)
        plt.close(fig)
        write_json(
            folder / "example.json",
            {
                "seed": result["seed"],
                "policy": result["policy"],
                "profile": result.get("profile", "standard"),
                "visual_calls": result.get("visual_calls"),
                "precision_steps": result.get("precision_steps"),
                "success": bool(result["success"]),
                "collision": bool(result["collision"]),
                "timeout": bool(result["timeout"]),
                "steps": end,
                "seconds": round(end * DT, 1),
                "center_error_m": float(result["center_error_m"]),
                "heading_error_deg": float(result["heading_deg"]),
                "safety_brakes": result["safety_brakes"],
                "safety_slowdowns": result["safety_slowdowns"],
                "views": CAMERAS,
                "sample_steps": indices,
                "carla_frames": [self.frames[i][0] for i in indices],
            },
        )
