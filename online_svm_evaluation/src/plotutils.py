def significance_label(p):
    if p <= 0.001: return "***"
    elif p <= 0.01: return "**"
    elif p <= 0.05: return "*"
    else: return "ns"

def axes_to_data_y(ax, axes_y):
    inv = ax.transData.inverted()
    display = ax.transAxes.transform((0, axes_y))
    return inv.transform(display)[1]

def add_significance_bracket(ax, x1, x2, y_axes, h_axes, p_value, color="black", lw=1.2):
    y      = axes_to_data_y(ax, y_axes)
    y_top  = axes_to_data_y(ax, y_axes + h_axes)

    ax.plot([x1, x1, x2, x2],
            [y, y_top, y_top, y],
            lw=lw, color=color, clip_on=False)
    ax.text((x1 + x2) / 2, y_top, significance_label(p_value),
            ha="center", va="bottom", fontsize=18, color=color)
