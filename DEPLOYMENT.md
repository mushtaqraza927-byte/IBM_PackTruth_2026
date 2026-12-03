# DEPLOYMENT.md – PackTruth Deployment Guide

## Overview

PackTruth is a Streamlit-based data analytics application. It runs as a single-process
web application and stores all data in a local SQLite database. No external database,
message broker, or cloud service is required.

---

## Prerequisites

| Requirement | Minimum Version |
|-------------|----------------|
| Python | 3.11+ |
| pip | 23+ |
| Docker (optional) | 24+ |

---

## 1. Local Development Deployment

### 1.1 Install dependencies

```bash
# From the workspace root (IBM Miniproject/)
python -m pip install -r requirements.txt
```

### 1.2 (Optional) Configure environment

```bash
cp .env.example .env
# Edit .env to set PACKTRUTH_DB_PATH if you want a custom SQLite location
```

### 1.3 Launch the dashboard

```bash
# Windows
py -m streamlit run packtruth/app.py

# macOS / Linux
python -m streamlit run packtruth/app.py
```

Open **http://localhost:8501** in your browser.

### 1.4 Generate test datasets (optional)

```bash
py packtruth/tests/generate_test_data.py
```

---

## 2. Docker Deployment

### 2.1 Build the image

```bash
docker build -t packtruth:latest .
```

### 2.2 Run with an ephemeral database (dev / demo)

```bash
docker run -p 8501:8501 packtruth:latest
```

### 2.3 Run with a persistent database volume (recommended for production)

```bash
# Create a named volume
docker volume create packtruth_data

# Run with the volume mounted
docker run -p 8501:8501 \
  -v packtruth_data:/app/packtruth/data \
  -e PACKTRUTH_DB_PATH=/app/packtruth/data/packtruth.db \
  packtruth:latest
```

### 2.4 Run with environment variables from a file

```bash
docker run -p 8501:8501 \
  --env-file .env \
  -v packtruth_data:/app/packtruth/data \
  packtruth:latest
```

---

## 3. Streamlit Community Cloud Deployment

1. Push the repository to GitHub (ensure `.gitignore` excludes `*.db` and `.env`).
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select the repository and set the **main file path** to `packtruth/app.py`.
4. Under **Advanced settings → Secrets**, add:
   ```toml
   PACKTRUTH_DB_PATH = "/mount/src/packtruth/data/packtruth.db"
   ```
5. Click **Deploy**.

> **Note:** Streamlit Cloud resets ephemeral storage on each restart. For persistent
> data across restarts, use an external SQLite-compatible service or export reports
> as CSV downloads.

---

## 4. Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `PACKTRUTH_DB_PATH` | `packtruth/data/packtruth.db` | SQLite database file path |
| `PACKTRUTH_LOG_LEVEL` | `INFO` | Logging verbosity |
| `PACKTRUTH_ENABLE_PART3` | `1` | Enable Part 3 analytics (set `0` to disable) |
| `PACKTRUTH_ENABLE_PART4` | `1` | Enable Part 4 AI/ML (set `0` for lighter deployments) |
| `STREAMLIT_SERVER_MAX_UPLOAD_SIZE` | `100` | Max upload size in MB |

---

## 5. Database

- PackTruth uses **SQLite** (single file, zero configuration).
- The database is **auto-created** on first run.
- The file is located at `PACKTRUTH_DB_PATH` (default: `packtruth/data/packtruth.db`).
- **Back up** the `.db` file before upgrades:
  ```bash
  cp packtruth/data/packtruth.db packtruth/data/packtruth.db.bak
  ```
- Schema migrations use `CREATE TABLE IF NOT EXISTS` — backward-compatible.

---

## 6. Performance Guidance

| Dataset Size | Recommended Setting |
|-------------|---------------------|
| < 10,000 rows | All features enabled |
| 10,000–50,000 rows | Parts 1–3 enabled; Part 4 optional |
| > 50,000 rows | Disable Part 4 (`PACKTRUTH_ENABLE_PART4=0`) for faster processing |

---

## 7. Known Limitations

1. **No user authentication.** PackTruth does not implement login or access control.
   Deploy behind a reverse proxy (Nginx + Basic Auth, Cloudflare Access, etc.) for
   any public-facing deployment.

2. **SQLite is single-writer.** Concurrent uploads from multiple users may queue.
   For high-concurrency deployments, consider a Postgres-backed storage layer (not
   currently implemented).

3. **In-memory processing.** All data is processed in RAM. Very large datasets
   (> 500,000 rows) may exhaust memory on small instances.

4. **Stateless containers.** The database is lost when a Docker container restarts
   without a persistent volume. Always use `--volume` in production.

5. **Streamlit session state.** Results are stored in browser session state. Refreshing
   the browser clears the current session; the database retains historical sessions.

---

## 8. Troubleshooting

| Symptom | Solution |
|---------|---------|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| `streamlit: command not found` | Use `python -m streamlit run packtruth/app.py` |
| Database locked error | Ensure only one process writes to the DB at a time |
| Blank dashboard after upload | Check the browser console; check Streamlit logs for errors |
| Memory error on large files | Reduce dataset size or disable Part 4 analytics |
| Docker port 8501 not reachable | Ensure `-p 8501:8501` is passed and no firewall blocks the port |
