# Stage 2 Streamlit Web App

Streamlit implementation of the **Stage 2A (Auto-Restoration + YOLOv9 + SCRFD WBF + Landmark Gate)** and **Stage 2B (ArcFace Strict Recognition)** pipeline.

## Run Locally on Mac
```bash
cd "stage2_proposed"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy Free to Streamlit Community Cloud
1. Create a **new GitHub repository** containing **only** the contents of `stage2_proposed/` (do **not** upload `WIDER_train/val/test` zip files):
   - `app.py`
   - `requirements.txt`
   - `packages.txt`
   - `.streamlit/config.toml`
   - `yolov9_face_best.pt` *(copy from `trained/yolov9_face_best.pt`)*
   - `results/`
   - `embeddings/custom_arcface_faces.pkl` *(optional pre-enrolled faces)*
2. Go to [share.streamlit.io](https://share.streamlit.io), connect your GitHub repo, set **Main file path** to `app.py`, and under **Advanced settings** select **Python 3.11**.
3. Click **Deploy** to get your free permanent `https://<app-name>.streamlit.app` link.
