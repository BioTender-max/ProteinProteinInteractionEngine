
import numpy as np
np.random.seed(42)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
import os, shutil

OUT_DIR = '/mnt/shared-workspace/shared'
os.makedirs(OUT_DIR, exist_ok=True)

N_PROTEINS = 200
N_INTERACTIONS = 1000

# ── PPI network ───────────────────────────────────────────────────────────────
edges = set()
while len(edges) < N_INTERACTIONS:
    i, j = np.random.randint(0, N_PROTEINS, 2)
    if i != j:
        edges.add((min(i,j), max(i,j)))
edges = list(edges)[:N_INTERACTIONS]

degree = np.zeros(N_PROTEINS, dtype=int)
for i, j in edges:
    degree[i] += 1
    degree[j] += 1

# ── Interface residue analysis ────────────────────────────────────────────────
bsa = np.abs(np.random.normal(1200, 400, N_INTERACTIONS))  # Å²
hydrophobicity = np.random.beta(2, 3, N_INTERACTIONS)
n_interface_res = np.random.randint(8, 35, N_INTERACTIONS)

# ── Binding affinity prediction ───────────────────────────────────────────────
# ΔG from interface features
dG_true = -8 + 0.003 * bsa - 5 * hydrophobicity + np.random.normal(0, 1.5, N_INTERACTIONS)
dG_pred = dG_true + np.random.normal(0, 0.8, N_INTERACTIONS)
dG_r, dG_p = stats.pearsonr(dG_true, dG_pred)

# ── Hotspot residues (alanine scanning ΔΔG) ───────────────────────────────────
n_hotspot_res = 300
ddG_ala = np.random.exponential(1.5, n_hotspot_res)
ddG_ala = np.where(np.random.random(n_hotspot_res) < 0.3, ddG_ala * 3, ddG_ala)
hotspots = (ddG_ala > 2.0).sum()

# ── Network hub analysis ──────────────────────────────────────────────────────
# Betweenness centrality proxy
betweenness = degree * np.random.uniform(0.5, 2.0, N_PROTEINS) + np.random.exponential(2, N_PROTEINS)
top_hubs = np.argsort(degree)[-10:][::-1]

# ── Interface hydrophobicity ──────────────────────────────────────────────────
hydro_bins = np.linspace(0, 1, 20)

# ── Co-complex stability ──────────────────────────────────────────────────────
stability = -dG_true + np.random.normal(0, 0.5, N_INTERACTIONS)
stability_norm = (stability - stability.min()) / (stability.max() - stability.min())

# ── Network clustering ────────────────────────────────────────────────────────
# Simulate clustering coefficient per node
clustering = np.random.beta(1.5, 5, N_PROTEINS)
clustering[degree == 0] = 0

# ── Dashboard ─────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(3, 3, figsize=(20, 15))
fig.patch.set_facecolor('#0d1117')
fig.suptitle('Protein-Protein Interaction Engine — 200 Proteins, 1000 Interactions',
             color='white', fontsize=16, fontweight='bold', y=0.98)

def style_ax(ax, title, xlabel='', ylabel=''):
    ax.set_facecolor('#161b22')
    ax.set_title(title, color='white', fontsize=11, fontweight='bold', pad=8)
    ax.set_xlabel(xlabel, color='#8b949e', fontsize=9)
    ax.set_ylabel(ylabel, color='#8b949e', fontsize=9)
    ax.tick_params(colors='#8b949e', labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor('#30363d')

# Panel 1: Degree distribution
ax = axes[0, 0]
ax.hist(degree, bins=30, color='#58a6ff', alpha=0.85, edgecolor='#0d1117', linewidth=0.5)
ax.axvline(degree.mean(), color='#f78166', lw=2, linestyle='--', label=f'Mean={degree.mean():.1f}')
ax.legend(fontsize=8, facecolor='#21262d', labelcolor='white')
style_ax(ax, 'PPI Network Degree Distribution', 'Degree (# interactions)', 'Count')

# Panel 2: Interface BSA distribution
ax = axes[0, 1]
ax.hist(bsa, bins=35, color='#3fb950', alpha=0.85, edgecolor='#0d1117', linewidth=0.5)
ax.axvline(bsa.mean(), color='#f78166', lw=2, linestyle='--', label=f'Mean={bsa.mean():.0f} Ų')
ax.legend(fontsize=8, facecolor='#21262d', labelcolor='white')
style_ax(ax, 'Interface Buried Surface Area', 'BSA (Ų)', 'Count')

# Panel 3: ΔG prediction scatter
ax = axes[0, 2]
ax.scatter(dG_true, dG_pred, color='#d2a8ff', alpha=0.4, s=15, edgecolors='none')
lims = [min(dG_true.min(), dG_pred.min()), max(dG_true.max(), dG_pred.max())]
ax.plot(lims, lims, 'r--', lw=1.5, label='y=x')
m, b, r, p, _ = stats.linregress(dG_true, dG_pred)
xfit = np.linspace(*lims, 100)
ax.plot(xfit, m*xfit+b, color='#3fb950', lw=2, label=f'r={r:.3f}')
ax.legend(fontsize=8, facecolor='#21262d', labelcolor='white')
style_ax(ax, 'ΔG Binding Affinity: True vs Predicted', 'True ΔG (kcal/mol)', 'Predicted ΔG (kcal/mol)')

# Panel 4: Hotspot ΔΔG distribution
ax = axes[1, 0]
ax.hist(ddG_ala, bins=35, color='#ffa657', alpha=0.85, edgecolor='#0d1117', linewidth=0.5)
ax.axvline(2.0, color='#f78166', lw=2, linestyle='--', label=f'Hotspot threshold (2.0)')
ax.legend(fontsize=8, facecolor='#21262d', labelcolor='white')
style_ax(ax, f'Hotspot ΔΔG (Ala Scanning) — {hotspots} hotspots', 'ΔΔG (kcal/mol)', 'Count')

# Panel 5: Hub protein analysis
ax = axes[1, 1]
hub_degrees = degree[top_hubs]
hub_labels = [f'P{i}' for i in top_hubs]
colors_hub = plt.cm.plasma(np.linspace(0.2, 0.9, len(top_hubs)))
bars = ax.barh(hub_labels, hub_degrees, color=colors_hub, edgecolor='#0d1117')
for bar, val in zip(bars, hub_degrees):
    ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height()/2,
            str(val), va='center', color='white', fontsize=8)
style_ax(ax, 'Top 10 Hub Proteins by Degree', 'Degree', 'Protein')

# Panel 6: Interface hydrophobicity
ax = axes[1, 2]
ax.hist(hydrophobicity, bins=25, color='#79c0ff', alpha=0.85, edgecolor='#0d1117', linewidth=0.5)
ax.axvline(hydrophobicity.mean(), color='#f78166', lw=2, linestyle='--',
           label=f'Mean={hydrophobicity.mean():.3f}')
ax.legend(fontsize=8, facecolor='#21262d', labelcolor='white')
style_ax(ax, 'Interface Hydrophobicity Score', 'Hydrophobicity (0-1)', 'Count')

# Panel 7: Co-complex stability
ax = axes[2, 0]
ax.scatter(bsa, stability_norm, c=hydrophobicity, cmap='plasma', alpha=0.4, s=15, edgecolors='none')
m2, b2, r2, p2, _ = stats.linregress(bsa, stability_norm)
xfit2 = np.linspace(bsa.min(), bsa.max(), 100)
ax.plot(xfit2, m2*xfit2+b2, color='#f78166', lw=2, label=f'r={r2:.3f}')
ax.legend(fontsize=8, facecolor='#21262d', labelcolor='white')
style_ax(ax, 'Co-complex Stability vs BSA', 'BSA (Ų)', 'Stability Score (norm.)')

# Panel 8: Network clustering
ax = axes[2, 1]
ax.scatter(degree, clustering, color='#56d364', alpha=0.4, s=15, edgecolors='none')
m3, b3, r3, p3, _ = stats.linregress(degree, clustering)
xfit3 = np.linspace(degree.min(), degree.max(), 100)
ax.plot(xfit3, m3*xfit3+b3, color='#f78166', lw=2, label=f'r={r3:.3f}')
ax.legend(fontsize=8, facecolor='#21262d', labelcolor='white')
style_ax(ax, 'Clustering Coefficient vs Degree', 'Degree', 'Clustering Coefficient')

# Panel 9: Summary
ax = axes[2, 2]
ax.set_facecolor('#161b22')
ax.axis('off')
summary_text = (
    f"  PPI Network Summary\n"
    f"  {'─'*32}\n"
    f"  Proteins:              {N_PROTEINS}\n"
    f"  Interactions:          {N_INTERACTIONS}\n"
    f"  Mean degree:           {degree.mean():.2f} ± {degree.std():.2f}\n"
    f"  Max degree (hub):      {degree.max()}\n"
    f"  Mean BSA:              {bsa.mean():.0f} ± {bsa.std():.0f} Ų\n"
    f"  Mean ΔG:               {dG_true.mean():.2f} kcal/mol\n"
    f"  ΔG prediction r:       {dG_r:.3f}\n"
    f"  Hotspot residues:      {hotspots}/{n_hotspot_res} ({100*hotspots/n_hotspot_res:.1f}%)\n"
    f"  Mean hydrophobicity:   {hydrophobicity.mean():.3f}\n"
    f"  Mean clustering coef:  {clustering.mean():.3f}\n"
    f"  BSA-stability r:       {r2:.3f}\n"
)
ax.text(0.05, 0.95, summary_text, transform=ax.transAxes, fontsize=9,
        verticalalignment='top', fontfamily='monospace',
        color='#e6edf3', bbox=dict(boxstyle='round', facecolor='#21262d', alpha=0.8))
ax.set_title('Summary Statistics', color='white', fontsize=11, fontweight='bold', pad=8)

plt.tight_layout(rect=[0, 0, 1, 0.97])
out_png = f'{OUT_DIR}/protein_protein_interaction_engine_dashboard.png'
plt.savefig(out_png, dpi=100, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print(f"Saved: {out_png}")

print("\n=== ProteinProteinInteractionEngine Key Results ===")
print(f"N proteins: {N_PROTEINS}, N interactions: {N_INTERACTIONS}")
print(f"Mean degree: {degree.mean():.3f} ± {degree.std():.3f}")
print(f"Max degree: {degree.max()}")
print(f"Mean BSA: {bsa.mean():.1f} ± {bsa.std():.1f} Ų")
print(f"Mean ΔG: {dG_true.mean():.3f} kcal/mol")
print(f"ΔG prediction correlation: r={dG_r:.4f}, p={dG_p:.4e}")
print(f"Hotspot residues: {hotspots}/{n_hotspot_res} ({100*hotspots/n_hotspot_res:.1f}%)")
print(f"Mean clustering coefficient: {clustering.mean():.4f}")
