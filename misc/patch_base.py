with open("pipeline/visualization/base.py", "r") as f:
    content = f.read()

new_content = content.replace(
"""def save_plot(fig: plt.Figure, path: str, dpi: int = 300, close: bool = True) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=dpi, bbox_inches="tight")
    if close:
        plt.close(fig)""",
"""def save_plot(fig: plt.Figure, path: str, dpi: int = 300, close: bool = True) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(target, dpi=dpi, bbox_inches="tight")
    finally:
        if close:
            plt.close(fig)"""
)

with open("pipeline/visualization/base.py", "w") as f:
    f.write(new_content)
