"""
Streamlit UI to explore Euler's product identity numerically.

It reuses the computation utilities from `euler_product_demo.py` to compare
partial Dirichlet series sums and partial Euler products for zeta(k), k > 1.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import pandas as pd
import streamlit as st

from euler_product_demo import (
    convergence_table,
    zeta_partial_sum,
    zeta_euler_product_partial,
)


st.set_page_config(page_title="Euler Product Explorer", layout="wide")

st.title("Euler Product Explorer")
st.markdown(
    """
For any real k > 1,

\[\zeta(k) = \sum_{n=1}^{\infty} \frac{1}{n^k} = \prod_{p\ \text{prime}} \frac{1}{1 - p^{-k}}\]

This app compares partial sums and partial products to illustrate convergence.
"""
)


with st.sidebar:
    st.header("Parameters")
    k = st.number_input("k (must be > 1)", min_value=1.01, value=2.0, step=0.1)
    n_max = st.number_input(
        "Max n for series (n_max)", min_value=100, value=100000, step=100
    )
    p_max = st.number_input(
        "Max prime value (p_max)", min_value=100, value=100000, step=100
    )
    rows = st.slider("Rows (geometric spacing)", min_value=3, max_value=10, value=6)
    run = st.button("Compute")


def _geom_sequence(max_value: int, rows: int) -> List[int]:
    if rows <= 1:
        return [int(max_value)]
    values = sorted({max(10, int(round(max_value ** (i / (rows - 1))))) for i in range(rows)})
    values[-1] = int(max_value)
    return values


def _build_dataframe(k_value: float, n_cutoffs: List[int], p_cutoffs: List[int]) -> pd.DataFrame:
    rows = convergence_table([k_value], n_cutoffs, p_cutoffs)
    df = pd.DataFrame(rows, columns=["k", "n_max", "p_max", "series", "product", "abs_diff"])
    return df


if run:
    if k <= 1.0:
        st.error("k must be greater than 1.")
    else:
        n_cutoffs = _geom_sequence(int(n_max), int(rows))
        p_cutoffs = _geom_sequence(int(p_max), int(rows))

        df = _build_dataframe(k, n_cutoffs, p_cutoffs)

        st.subheader("Convergence Table")
        st.dataframe(df, use_container_width=True)

        # Charts for fixed n_max (largest) varying p_max, and fixed p_max (largest) varying n_max
        st.subheader("Convergence Charts")
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Fix n_max = max, vary p_max**")
            df_p = df[df["n_max"] == max(n_cutoffs)].sort_values("p_max")
            st.line_chart(df_p.set_index("p_max")["abs_diff"], height=280)

        with col2:
            st.markdown("**Fix p_max = max, vary n_max**")
            df_n = df[df["p_max"] == max(p_cutoffs)].sort_values("n_max")
            st.line_chart(df_n.set_index("n_max")["abs_diff"], height=280)

        # Show a single high-cutoff estimate side-by-side
        st.subheader("High-cutoff Estimate (largest n_max and p_max)")
        s_val = df_n.iloc[-1]["series"] if not df_n.empty else float("nan")
        p_val = df_p.iloc[-1]["product"] if not df_p.empty else float("nan")
        diff = abs(s_val - p_val)
        c1, c2, c3 = st.columns(3)
        c1.metric("Series (partial)", f"{s_val:.12f}")
        c2.metric("Product (partial)", f"{p_val:.12f}")
        c3.metric("|Difference|", f"{diff:.3e}")
else:
    st.info("Set parameters in the sidebar and click Compute.")


