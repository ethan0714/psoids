"""
Generate a clean PSO-FL Server-Client Data Flow diagram.
Focuses on the data flow between server side and client side.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# ── Figure setup ──────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 9))
ax.set_xlim(0, 14)
ax.set_ylim(0, 9)
ax.axis('off')
fig.patch.set_facecolor('white')

# ── Background zones ─────────────────────────────────────────────────
# Server side (left)
server_bg = FancyBboxPatch(
    (0.3, 0.4), 6.2, 8.0,
    boxstyle="round,pad=0.15", linewidth=1.5,
    edgecolor='#4A90D9', facecolor='#EBF3FC', alpha=0.5
)
ax.add_patch(server_bg)
ax.text(3.4, 8.15, 'Server Side', fontsize=16, fontweight='bold',
        color='#2C5F9E', ha='center', va='center')

# Client side (right)
client_bg = FancyBboxPatch(
    (7.5, 0.4), 6.2, 8.0,
    boxstyle="round,pad=0.15", linewidth=1.5,
    edgecolor='#D97A2A', facecolor='#FDF3E7', alpha=0.5
)
ax.add_patch(client_bg)
ax.text(10.6, 8.15, 'Client Side', fontsize=16, fontweight='bold',
        color='#A0522D', ha='center', va='center')

# Dashed divider
ax.plot([7.0, 7.0], [0.5, 8.3], ls='--', lw=1.5, color='#999999', zorder=0)

# ── Helper: draw a node box ──────────────────────────────────────────
def draw_node(x, y, w, h, label, sublabel=None, color='#FFFFFF',
              edge_color='#333333', fontsize=12):
    box = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.12", linewidth=1.8,
        edgecolor=edge_color, facecolor=color, zorder=3
    )
    ax.add_patch(box)
    if sublabel:
        ax.text(x, y + 0.15, label, fontsize=fontsize, fontweight='bold',
                ha='center', va='center', zorder=4)
        ax.text(x, y - 0.22, sublabel, fontsize=9, color='#555555',
                ha='center', va='center', zorder=4)
    else:
        ax.text(x, y, label, fontsize=fontsize, fontweight='bold',
                ha='center', va='center', zorder=4)


# ── Helper: draw a curved arrow ──────────────────────────────────────
def draw_arrow(x1, y1, x2, y2, label='', color='#333333', lw=2.0,
               connectionstyle='arc3,rad=0.0', label_offset=(0, 0.18),
               fontsize=9, ha='center'):
    arrow = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle='->', mutation_scale=18, lw=lw,
        color=color, connectionstyle=connectionstyle, zorder=2
    )
    ax.add_patch(arrow)
    if label:
        mx = (x1 + x2) / 2 + label_offset[0]
        my = (y1 + y2) / 2 + label_offset[1]
        ax.text(mx, my, label, fontsize=fontsize, color=color,
                ha=ha, va='center', zorder=5,
                bbox=dict(boxstyle='round,pad=0.15', fc='white',
                          ec='none', alpha=0.85))


# ── Node positions ───────────────────────────────────────────────────
# Server side nodes
gm_x, gm_y = 3.0, 7.2          # Global Model
pso_x, pso_y = 2.2, 5.3        # PSO Client Selection
fedavg_x, fedavg_y = 4.6, 3.2  # FedAvg Aggregation
geval_x, geval_y = 2.2, 2.0    # Global Evaluation
fb_x, fb_y = 2.2, 0.9          # Fitness Feedback (for PSO loop)

# Client side nodes
sel_x, sel_y = 10.6, 7.2       # Selected Clients
lt_x, lt_y = 10.6, 5.3         # Local Training
mu_x, mu_y = 10.6, 3.2         # Model Updates

# ── Draw nodes ───────────────────────────────────────────────────────
nw, nh = 2.4, 0.85  # node width / height

draw_node(gm_x, gm_y, nw, nh, 'Global Model', color='#D6EAF8',
          edge_color='#2C5F9E')
draw_node(pso_x, pso_y, nw, nh, 'PSO Selection',
          sublabel='20 particles × 10 iter',
          color='#FADBD8', edge_color='#C0392B')
draw_node(fedavg_x, fedavg_y, nw, nh, 'FedAvg',
          sublabel='Aggregation',
          color='#D5F5E3', edge_color='#1E8449')
draw_node(geval_x, geval_y, nw, nh, 'Global Eval',
          sublabel='50 test clients, 15 classes',
          color='#FCF3CF', edge_color='#B7950B')
draw_node(fb_x, fb_y, 1.8, 0.55, 'Fitness: acc / loss',
          color='#F5E6FF', edge_color='#7D3C98', fontsize=10)

draw_node(sel_x, sel_y, nw, nh, 'Selected Clients',
          sublabel='n clients / round',
          color='#FDEBD0', edge_color='#D97A2A')
draw_node(lt_x, lt_y, nw, nh, 'Local Training',
          sublabel='FNN · Non-IID · 3/15 cls',
          color='#FDEBD0', edge_color='#D97A2A')
draw_node(mu_x, mu_y, nw, nh, 'Model Updates',
          sublabel='Δw',
          color='#FDEBD0', edge_color='#D97A2A')

# ── Draw arrows (data flow) ─────────────────────────────────────────
# 1. Global Model  ──►  Selected Clients  (Distribute Weights)
draw_arrow(gm_x + 1.2, gm_y, sel_x - 1.2, sel_y,
           label='Distribute Weights', color='#2980B9', lw=2.5,
           label_offset=(0, 0.25), fontsize=10)

# 2. Selected Clients  ──►  Local Training  (Train)
draw_arrow(sel_x, sel_y - nh / 2, lt_x, lt_y + nh / 2,
           label='Train', color='#D97A2A', lw=2.0,
           label_offset=(0.35, 0), fontsize=10)

# 3. Local Training  ──►  Model Updates
draw_arrow(lt_x, lt_y - nh / 2, mu_x, mu_y + nh / 2,
           label='', color='#D97A2A', lw=2.0)

# 4. Model Updates  ──►  FedAvg Aggregation  (Upload Δw)
draw_arrow(mu_x - 1.2, mu_y, fedavg_x + 1.2, fedavg_y,
           label='Upload Δw', color='#1E8449', lw=2.5,
           label_offset=(0, 0.25), fontsize=10)

# 5. FedAvg  ──►  Global Model  (Update)
draw_arrow(fedavg_x - 0.3, fedavg_y + nh / 2, gm_x + 0.3, gm_y - nh / 2,
           label='Update', color='#1E8449', lw=2.0,
           connectionstyle='arc3,rad=-0.25',
           label_offset=(0.5, 0), fontsize=10)

# 6. PSO Selection  ──►  Selected Clients  (Select n clients)
draw_arrow(pso_x + 1.2, pso_y + 0.1, sel_x - 1.2, sel_y - 0.35,
           label='Select n clients', color='#C0392B', lw=2.0,
           connectionstyle='arc3,rad=-0.08',
           label_offset=(0, 0.25), fontsize=10)

# 7. Global Model  ──►  Global Eval
draw_arrow(gm_x - 0.8, gm_y - nh / 2, geval_x, geval_y + nh / 2,
           label='Evaluate', color='#B7950B', lw=1.8,
           connectionstyle='arc3,rad=0.15',
           label_offset=(-0.45, 0), fontsize=9)

# 8. Global Eval  ──►  Fitness Feedback
draw_arrow(geval_x, geval_y - nh / 2, fb_x, fb_y + 0.28,
           label='', color='#7D3C98', lw=1.8)

# 9. Fitness Feedback  ──►  PSO Selection  (Feedback loop)
draw_arrow(fb_x, fb_y + 0.28, pso_x, pso_y - nh / 2,
           label='', color='#7D3C98', lw=1.8,
           connectionstyle='arc3,rad=-0.35')
ax.text(1.15, 3.1, 'PSO\nFeedback\nLoop', fontsize=8, color='#7D3C98',
        ha='center', va='center', fontstyle='italic')

# ── Round indicator ──────────────────────────────────────────────────
ax.annotate('', xy=(12.8, 7.8), xytext=(12.8, 2.5),
            arrowprops=dict(arrowstyle='->', color='#888888',
                            lw=1.5, ls='--',
                            connectionstyle='arc3,rad=-0.6'))
ax.text(13.35, 5.2, 'Round\nt → t+1', fontsize=10, color='#888888',
        ha='center', va='center', fontstyle='italic', rotation=90)

# ── Title ────────────────────────────────────────────────────────────
ax.text(7.0, 8.75, 'PSO-FL System: Server–Client Data Flow',
        fontsize=18, fontweight='bold', ha='center', va='center',
        color='#222222')

# ── Legend ────────────────────────────────────────────────────────────
legend_items = [
    mpatches.Patch(color='#2980B9', label='Model Distribution'),
    mpatches.Patch(color='#1E8449', label='Aggregation'),
    mpatches.Patch(color='#C0392B', label='PSO Selection'),
    mpatches.Patch(color='#7D3C98', label='Feedback Loop'),
    mpatches.Patch(color='#D97A2A', label='Client Training'),
]
ax.legend(handles=legend_items, loc='lower center', ncol=5,
          fontsize=9, frameon=True, fancybox=True,
          edgecolor='#CCCCCC', framealpha=0.9,
          bbox_to_anchor=(0.5, -0.01))

plt.tight_layout()
output_path = '/home/ethan/psoids/Code & Results/Figures/pso_fl_data_flow_v2.png'
plt.savefig(output_path, dpi=200, bbox_inches='tight',
            facecolor='white', edgecolor='none')
print(f"Saved to {output_path}")
