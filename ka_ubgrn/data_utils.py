"""Standardized dataset and CellOracle promoter-prior loaders using repository-relative paths."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"

BEELINE_CHIP_FILENAMES = {
    "mESC": "mESC-ChIP-seq-network.csv",
    "mDC": "mDC-ChIP-seq-network.csv",
    "mHSC-E": "mHSC-ChIP-seq-network.csv",
    "mHSC-GM": "mHSC-ChIP-seq-network.csv",
    "mHSC-L": "mHSC-ChIP-seq-network.csv",
    "hESC": "hESC-ChIP-seq-network.csv",
    "hHep": "HepG2-ChIP-seq-network.csv",
}

MHSC_PAPER_COUNTS = {"mHSC-E": (29, 20039), "mHSC-GM": (22, 13596), "mHSC-L": (16, 8400)}
CANDIDATE_COLUMNS = ["TF_index", "Target_index", "Label"]


def load_hillsde_synthetic(data_dir: Path | None = None):
    """Load the bundled HillSDE_Synthetic benchmark (expression, edges, noisy uneven prior)."""
    base = Path(data_dir) if data_dir is not None else (DATA_DIR / "HillSDE_Synthetic")
    expr_df = pd.read_csv(base / "ExpressionData.csv", index_col=0)
    genes = [str(g).strip().upper() for g in expr_df.index]
    g2i = {g: i for i, g in enumerate(genes)}
    x_raw = expr_df.to_numpy(dtype=np.float32)

    gt_df = pd.read_csv(base / "HillSDE_Synthetic-ground-truth-network.csv")
    tf_col = "Gene1" if "Gene1" in gt_df.columns else gt_df.columns[0]
    tg_col = "Gene2" if "Gene2" in gt_df.columns else gt_df.columns[1]
    pos_set = set()
    tfs_set = set()
    for _, row in gt_df.iterrows():
        u_s = str(row[tf_col]).strip().upper()
        v_s = str(row[tg_col]).strip().upper()
        if u_s in g2i and v_s in g2i and u_s != v_s:
            pos_set.add((g2i[u_s], g2i[v_s]))
            tfs_set.add(g2i[u_s])

    rows = []
    n_genes = len(genes)
    for u in sorted(tfs_set):
        for v in range(n_genes):
            if u == v:
                continue
            rows.append((u, v, 1 if (u, v) in pos_set else 0))
    all_edges = pd.DataFrame(rows, columns=["TF_index", "Target_index", "Label"])

    npz = np.load(base / "A_prior_noisy_base.npz")
    key = "A_prior" if "A_prior" in npz.files else npz.files[0]
    A_prior = npz[key].astype(np.float32)
    out_deg = A_prior.sum(axis=1).astype(np.float32)
    return all_edges, x_raw, A_prior, out_deg, genes


def load_beeline_raw_dataset(
    dataset: str,
    top_n: int = 500,
    data_root: Path | None = None,
    neg_seed: int = 2026,
):
    """Build exact BEELINE TFs+top_n candidate set directly from raw BEELINE archive files.

    Expects `<data_root>/<dataset>/` containing:
      - ExpressionData.csv
      - GeneOrdering.csv
      - <ChIP-seq-network>.csv (see BEELINE_CHIP_FILENAMES)
    """
    root = Path(data_root) if data_root is not None else DATA_DIR
    ds_dir = root / dataset
    if not ds_dir.exists():
        raise FileNotFoundError(
            f"BEELINE dataset directory not found: {ds_dir}. "
            "Follow DATA_SOURCES.md to download official BEELINE archive (Zenodo 10.5281/zenodo.3378975)."
        )
    net_name = BEELINE_CHIP_FILENAMES.get(dataset, f"{dataset}-ChIP-seq-network.csv")
    expr_full = pd.read_csv(ds_dir / "ExpressionData.csv", index_col=0)
    go = pd.read_csv(ds_dir / "GeneOrdering.csv", index_col=0)
    net = pd.read_csv(ds_dir / net_name)

    eu = {str(g).upper(): str(g) for g in expr_full.index}
    tfs_in = sorted({eu[str(t).upper()] for t in net.iloc[:, 0] if str(t).upper() in eu})
    top_genes = [eu[str(g).upper()] for g in go.index if str(g).upper() in eu][:top_n]
    sub_genes = sorted(set(top_genes) | set(tfs_in))
    x_raw = expr_full.loc[sub_genes].to_numpy(dtype=np.float32)
    n_nodes = len(sub_genes)
    genes_upper = [g.upper() for g in sub_genes]
    g2i = {g: i for i, g in enumerate(genes_upper)}

    g1 = net.iloc[:, 0].astype(str).str.upper()
    g2 = net.iloc[:, 1].astype(str).str.upper()
    sn = net[g1.isin(g2i) & g2.isin(g2i) & (g1 != g2)].copy()
    sn["TF_index"] = g1.loc[sn.index].map(g2i).astype(int)
    sn["Target_index"] = g2.loc[sn.index].map(g2i).astype(int)
    pos_df = sn[["TF_index", "Target_index"]].drop_duplicates().reset_index(drop=True)
    pos_df["Label"] = 1

    pos_set = set(zip(pos_df["TF_index"], pos_df["Target_index"]))
    rng = np.random.default_rng(neg_seed)
    neg_rows = []
    all_targets = np.arange(n_nodes)
    for tf, grp in pos_df.groupby("TF_index"):
        cand = [v for v in all_targets if v != tf and (tf, v) not in pos_set]
        if not cand:
            continue
        for v in rng.choice(cand, size=min(len(grp), len(cand)), replace=False):
            neg_rows.append((int(tf), int(v), 0))
    all_edges = pd.concat(
        [pos_df, pd.DataFrame(neg_rows, columns=["TF_index", "Target_index", "Label"])],
        ignore_index=True,
    )
    return all_edges, x_raw, genes_upper


def build_celloracle_prior_matrix(
    prior_table: Path,
    genes_upper: list[str],
    active_tf_indices: list[int] | None = None,
) -> np.ndarray:
    """Align a CellOracle mm10/hg19 base GRN (.parquet or .csv) onto `genes_upper`."""
    prior_table = Path(prior_table)
    if not prior_table.exists():
        raise FileNotFoundError(f"CellOracle prior file not found: {prior_table}")

    if prior_table.suffix.lower() == ".parquet":
        co = pd.read_parquet(prior_table)
    else:
        co = pd.read_csv(prior_table)

    n_nodes = len(genes_upper)
    g2i = {g.upper(): i for i, g in enumerate(genes_upper)}
    A = np.zeros((n_nodes, n_nodes), dtype=np.float32)

    if "gene_short_name" in co.columns:
        co["symbol_key"] = co["gene_short_name"].astype(str).str.upper()
        tf_cols = [c for c in co.columns if c not in ("peak_id", "gene_short_name", "symbol_key")]
        co_mat = co.groupby("symbol_key", sort=False)[tf_cols].max()
        co_tf_map = {str(c).upper(): c for c in co_mat.columns}
        valid_targets = co_mat.index.intersection(list(g2i.keys()))
        tf_iter = active_tf_indices if active_tf_indices is not None else range(n_nodes)
        for tf_i in tf_iter:
            tf_u = genes_upper[int(tf_i)].upper()
            if tf_u in co_tf_map:
                col = co_tf_map[tf_u]
                hits = co_mat.loc[valid_targets, col]
                for tgt_u in hits[hits > 0].index:
                    vj = g2i[tgt_u]
                    if vj != int(tf_i):
                        A[int(tf_i), vj] = 1.0
    else:
        u_col = next((c for c in co.columns if c.lower() in ("tf", "source", "gene1", "regulator")), co.columns[0])
        v_col = next((c for c in co.columns if c.lower() in ("target", "gene2", "gene")), co.columns[1])
        for u_s, v_s in zip(co[u_col].astype(str), co[v_col].astype(str)):
            uk, vk = u_s.strip().upper(), v_s.strip().upper()
            if uk in g2i and vk in g2i and uk != vk:
                A[g2i[uk], g2i[vk]] = 1.0
    return A


def load_beeline_dataset(
    dataset: str,
    scale: str = "TFs+500",
    data_root: Path | None = None,
):
    """Convenience wrapper dispatching to `load_beeline_raw_dataset` (top_n=500 or 1000)."""
    top_n = 1000 if "1000" in str(scale) else 500
    return load_beeline_raw_dataset(dataset=dataset, top_n=top_n, data_root=data_root)


def load_standardized_mhsc_dataset(
    data_dir: Path,
    edges_csv: Path | None = None,
    gsp_csv: Path | None = None,
    neg_seed: int = 2026,
):
    """Load standardized mHSC lineage benchmark (`ExpressionData.csv`, optional `edges1.csv` GSP graph,
    and candidate edges from `edges_csv`, `candidate_edges.csv`, or `refNetwork.csv`).

    Returns
    -------
    all_edges : pd.DataFrame [TF_index, Target_index, Label]
    x_raw : np.ndarray (N_genes, N_cells)
    genes_upper : list[str]
    A_gsp : np.ndarray | None (N_genes, N_genes) binary GSP graph if `edges1.csv` / `gsp_csv` exists
    """
    data_dir = Path(data_dir)
    expr_df = pd.read_csv(data_dir / "ExpressionData.csv", index_col=0)
    genes_upper = [str(g).strip().upper() for g in expr_df.index]
    x_raw = expr_df.to_numpy(dtype=np.float32)
    n_nodes = len(genes_upper)
    g2i = {g: i for i, g in enumerate(genes_upper)}

    A_gsp = None
    gsp_path = Path(gsp_csv) if gsp_csv is not None else (data_dir / "edges1.csv")
    if gsp_path.exists():
        gsp = pd.read_csv(gsp_path)
        A_gsp = np.zeros((n_nodes, n_nodes), dtype=np.float32)
        s_col = "source" if "source" in gsp.columns else gsp.columns[0]
        t_col = "target" if "target" in gsp.columns else gsp.columns[1]
        A_gsp[gsp[s_col].to_numpy(np.int64), gsp[t_col].to_numpy(np.int64)] = 1.0
        np.fill_diagonal(A_gsp, 0.0)

    cand_path = Path(edges_csv) if edges_csv is not None else (data_dir / "candidate_edges.csv")
    if cand_path.exists():
        all_edges = pd.read_csv(cand_path)[["TF_index", "Target_index", "Label"]].drop_duplicates(
            subset=["TF_index", "Target_index"]
        ).reset_index(drop=True)
    elif (data_dir / "refNetwork.csv").exists():
        ref = pd.read_csv(data_dir / "refNetwork.csv")
        g1 = ref.iloc[:, 0].astype(str).str.upper()
        g2 = ref.iloc[:, 1].astype(str).str.upper()
        sn = ref[g1.isin(g2i) & g2.isin(g2i) & (g1 != g2)].copy()
        sn["TF_index"] = g1.loc[sn.index].map(g2i).astype(int)
        sn["Target_index"] = g2.loc[sn.index].map(g2i).astype(int)
        pos_df = sn[["TF_index", "Target_index"]].drop_duplicates().reset_index(drop=True)
        pos_df["Label"] = 1
        pos_set = set(zip(pos_df["TF_index"], pos_df["Target_index"]))
        rng = np.random.default_rng(neg_seed)
        neg_rows = []
        all_targets = np.arange(n_nodes)
        for tf, grp in pos_df.groupby("TF_index"):
            cand = [v for v in all_targets if v != tf and (tf, v) not in pos_set]
            for v in rng.choice(cand, size=min(len(grp), len(cand)), replace=False):
                neg_rows.append((int(tf), int(v), 0))
        all_edges = pd.concat(
            [pos_df, pd.DataFrame(neg_rows, columns=["TF_index", "Target_index", "Label"])],
            ignore_index=True,
        )
    else:
        raise FileNotFoundError(
            f"Neither {cand_path} nor refNetwork.csv found under {data_dir}."
        )
    return all_edges, x_raw, genes_upper, A_gsp


def load_paper_mhsc_dataset(
    dataset: str, data_root: Path, edges_csv: Path | None = None, gsp_csv: Path | None = None,
):
    """Load the paper's staged inputs without silently resampling negatives."""
    data_dir = data_root / dataset
    candidates = edges_csv if edges_csv is not None else data_dir / "candidate_edges.csv"
    gsp = gsp_csv if gsp_csv is not None else data_dir / "edges1.csv"
    for path in (data_dir / "ExpressionData.csv", candidates, gsp):
        if not path.is_file():
            raise FileNotFoundError(f"{dataset}: paper input missing: {path}. See DATA_SOURCES.md.")
    edges, expression, genes, graph = load_standardized_mhsc_dataset(data_dir, candidates, gsp)
    expected_tfs, expected_edges = MHSC_PAPER_COUNTS[dataset]
    if (edges["TF_index"].nunique(), len(edges)) != (expected_tfs, expected_edges):
        raise ValueError(f"{dataset}: expected {expected_tfs} TFs and {expected_edges} paper candidate edges.")
    indices = edges[["TF_index", "Target_index"]].to_numpy()
    if indices.dtype.kind not in "iu" or (indices < 0).any() or (indices >= len(genes)).any():
        raise ValueError(f"{dataset}: candidate edge indices must match the expression matrix row order.")
    if not edges["Label"].isin([0, 1]).all():
        raise ValueError(f"{dataset}: candidate labels must be binary.")
    return edges, expression, genes, graph
