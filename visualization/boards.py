import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROUTE_COLORS = ["#3498DB", "#E67E22", "#2ECC71"]

ROUTE_OFFSETS = [
    (-0.12, 0),
    (0, 0.12),
    (0.12, 0)
]

def get_attribute(obj, name, default=None):
    """Read an attribute from either an object or dictionary."""
    if isinstance(obj, dict):
        return obj.get(name, default)

    return getattr(obj, name, default)

def draw_board(
    routes,
    obstacles=None,
    dimensions=(7, 7),
    spawn=(0, 0),
    base=(6, 6),
    towers=None,
    intruders=None,
    show=True
):

    rows, cols = dimensions

    obstacles = obstacles if obstacles is not None else set()
    towers = towers if towers is not None else []
    intruders = intruders if intruders is not None else []

    fig, ax = plt.subplots(figsize=(8, 8))

    for r in range(rows):
        for c in range(cols):

            cell = Rectangle(
                (c - 0.5, r - 0.5),
                1,
                1,
                facecolor="#F4F6F7",
                edgecolor="#BFC9CA",
                linewidth=1
            )

            ax.add_patch(cell)

    for i, route in enumerate(routes):

        color = ROUTE_COLORS[i % len(ROUTE_COLORS)]
        dy, dx = ROUTE_OFFSETS[i % len(ROUTE_OFFSETS)]

        x = [c + dx for r, c in route]
        y = [r + dy for r, c in route]

        ax.plot(
            x,
            y,
            color=color,
            linewidth=4,
            marker="o",
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=1,
            zorder=3
        )

    for r, c in obstacles:

        obstacle = Rectangle(
            (c - 0.5, r - 0.5),
            1,
            1,
            facecolor="#34495E",
            edgecolor="black",
            zorder=4
        )

        ax.add_patch(obstacle)

        ax.text(
            c, r, "X",
            color="white",
            ha="center",
            va="center",
            fontsize=12,
            fontweight="bold",
            zorder=5
        )

    for tower in towers:

        position = get_attribute(tower, "position")

        if position is None:
            continue

        r, c = position
        name = get_attribute(tower, "name", "T")

        ax.scatter(
            c, r,
            marker="s",
            s=250,
            color="#8E44AD",
            edgecolors="white",
            linewidths=1.5,
            zorder=7
        )

        ax.text(
            c, r, str(name)[0],
            color="white",
            ha="center",
            va="center",
            fontweight="bold",
            zorder=8
        )

    for intruder in intruders:

        position = get_attribute(intruder, "position")

        if position is None:

            route_id = get_attribute(intruder, "route_id")
            path_index = get_attribute(intruder, "path_index", 0)

            if route_id is None or not (0 <= route_id < len(routes)):
                continue

            if not (0 <= path_index < len(routes[route_id])):
                continue

            position = routes[route_id][path_index]

        r, c = position

        ax.scatter(
            c, r,
            marker="^",
            s=200,
            color="#E74C3C",
            edgecolors="white",
            linewidths=1.5,
            zorder=9
        )

    ax.scatter(
        spawn[1], spawn[0],
        marker="o",
        s=350,
        color="#2980B9",
        edgecolors="white",
        linewidths=2,
        zorder=10
    )

    ax.text(
        spawn[1], spawn[0], "S",
        color="white",
        ha="center",
        va="center",
        fontweight="bold",
        zorder=11
    )

    ax.scatter(
        base[1], base[0],
        marker="*",
        s=450,
        color="#F1C40F",
        edgecolors="black",
        linewidths=1,
        zorder=10
    )

    ax.set_xticks(range(cols))
    ax.set_yticks(range(rows))

    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(rows - 0.5, -0.5)

    ax.set_aspect("equal")

    ax.set_xlabel("Column")
    ax.set_ylabel("Row")

    ax.set_title("GambitRL - Game Board", fontsize=15, pad=15)

    legend_handles = []

    for i in range(len(routes)):
        legend_handles.append(
            Line2D(
                [0], [0],
                color=ROUTE_COLORS[i % len(ROUTE_COLORS)],
                linewidth=4,
                label=f"Route {i + 1}"
            )
        )

    legend_handles.extend([
        Patch(facecolor="#34495E", label="Obstacle"),
        Line2D([0], [0], marker="s", color="w",
               markerfacecolor="#8E44AD", markersize=11,
               label="Tower"),
        Line2D([0], [0], marker="^", color="w",
               markerfacecolor="#E74C3C", markersize=11,
               label="Intruder"),
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor="#2980B9", markersize=11,
               label="Spawn"),
        Line2D([0], [0], marker="*", color="w",
               markerfacecolor="#F1C40F", markeredgecolor="black",
               markersize=13, label="Base")
    ])

    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.09),
        ncol=3,
        frameon=False
    )

    fig.tight_layout()

    if show:
        plt.show()

    return fig, ax
