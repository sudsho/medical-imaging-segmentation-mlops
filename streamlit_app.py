"""Streamlit UI: upload NIfTI, view slices, run segmentation via API gateway."""
from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
import streamlit as st
import requests

API_URL = os.getenv("API_URL", "http://localhost:8080")

st.set_page_config(page_title="Lung CT Segmentation", layout="wide")
st.title("3D Lung CT Segmentation")
st.caption("Not for clinical use. Research / portfolio demo.")

with st.sidebar:
    st.header("Server")
    api_url = st.text_input("API URL", value=API_URL)
    if st.button("ping /health"):
        try:
            r = requests.get(f"{api_url}/health", timeout=3)
            st.json(r.json())
        except Exception as e:
            st.error(str(e))

uploaded = st.file_uploader("Upload a chest CT (.nii.gz)", type=["nii", "gz"])
if uploaded is not None:
    raw = uploaded.read()
    st.info(f"received {len(raw) / 1e6:.2f} MB")

    try:
        import SimpleITK as sitk  # type: ignore
        tmp = Path(f"/tmp/_st_{uploaded.name}")
        tmp.write_bytes(raw)
        img = sitk.ReadImage(str(tmp))
        arr = sitk.GetArrayFromImage(img)  # (D, H, W)
        st.write(f"shape: {arr.shape} | spacing: {img.GetSpacing()}")
        z = st.slider("axial slice", 0, arr.shape[0] - 1, arr.shape[0] // 2)
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("CT")
            st.image(_window(arr[z]), clamp=True, use_column_width=True)
        with col2:
            st.subheader("CT (sagittal)")
            st.image(_window(arr[:, :, arr.shape[2] // 2]), clamp=True, use_column_width=True)
        if st.button("Run segmentation"):
            with st.spinner("Calling API..."):
                files = {"file": (uploaded.name, raw, "application/octet-stream")}
                r = requests.post(f"{api_url}/predict", files=files, timeout=120)
                if r.ok:
                    st.success(r.json())
                else:
                    st.error(f"{r.status_code}: {r.text}")
    except Exception as e:
        st.error(f"failed to load: {e}")


def _window(slc, lo=-1000, hi=400):
    s = np.clip(slc, lo, hi).astype(np.float32)
    s = (s - lo) / (hi - lo)
    return (s * 255).astype(np.uint8)
