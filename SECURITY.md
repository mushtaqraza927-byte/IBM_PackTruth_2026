# SECURITY.md – PackTruth Security Review

## 1. Executive Summary

PackTruth is a **single-tenant, no-authentication** data analytics application.
It is designed for use by a single trusted user or team on a controlled network.
It does **not** implement user login, role-based access control, or multi-tenancy.

Deployers must add their own authentication layer before exposing this application
to the public internet.

---

## 2. Security Controls Implemented

### 2.1 File Upload Validation

| Control | Implementation | Location |
|---------|---------------|----------|
| File size limit | 100 MB hard limit; rejects before parsing | `file_parser.py : MAX_FILE_SIZE_BYTES` |
| Extension whitelist | Only `csv`, `xlsx`, `xls`, `json` accepted | `file_parser.py : SUPPORTED_EXTENSIONS` |
| Empty file rejection | Raises `FileParseError` for 0-byte uploads | `file_parser.py : parse_file()` |
| Binary file rejection | Non-text files fail UTF-8 / Latin-1 decode | `file_parser.py : _read_csv()` |
| No code execution | Uploaded files are parsed as data only; never `exec()`'d | All parsers |

### 2.2 SQL Injection Prevention

| Control | Implementation | Location |
|---------|---------------|----------|
| Table-name whitelist | Only approved table names accepted in dynamic SQL | `storage.py : _ALLOWED_TABLES`, `_ALLOWED_TABLES_P3` |
| Parameterised queries | All user-supplied values use `?` placeholders | All `conn.execute()` calls |
| No string interpolation with user data | Column names and values never concatenated into SQL | `storage.py` |

### 2.3 Data Separation

| Control | Implementation |
|---------|---------------|
| Original data immutable | Raw upload stored separately; `cleaned_data` is a copy | `storage.py` |
| Session isolation | Each upload receives a unique UUID-based session ID | `pipeline.py : run_pipeline()` |
| No cross-session data access | Load functions filter strictly by `session_id` | `storage.py : _load_df()` |

### 2.4 Database Security

| Control | Implementation |
|---------|---------------|
| Foreign key enforcement | `PRAGMA foreign_keys=ON` on every connection | `storage.py : get_connection()` |
| WAL journal mode | Prevents corruption from concurrent reads | `storage.py : get_connection()` |
| Transaction safety | All writes use `with conn:` context manager | `storage.py` |
| No plaintext credentials | SQLite requires no credentials; no passwords stored | — |

---

## 3. Known Limitations and Deployment Warnings

### ⚠️ No User Authentication

PackTruth does **not** implement login, session tokens, or access control.
Any user with network access to port 8501 can:
- Upload datasets
- View all previously processed sessions
- Download all reports

**Mitigation for public deployments:**
- Streamlit Cloud: use team-only access or private repositories
- Self-hosted: place behind Nginx + HTTP Basic Auth or SSO
- Docker: bind to `127.0.0.1:8501` and tunnel via authenticated SSH

### ⚠️ No HTTPS by Default

Streamlit's built-in server does not terminate TLS.
Use a reverse proxy (Nginx, Caddy, Cloudflare Tunnel) to add HTTPS.

### ⚠️ SQLite Is Not Multi-User

Concurrent write operations will queue. With multiple simultaneous users, the
last writer wins for some operations. For multi-user deployments, migrate the
storage layer to PostgreSQL.

### ⚠️ CSV Formula Injection (Informational)

If a user exports PackTruth's output CSV to a spreadsheet application and that
application executes formula injection strings (e.g., `=HYPERLINK(...)`), it may
execute within the spreadsheet context — not within PackTruth. PackTruth does not
sanitise CSV output for downstream spreadsheet formula injection. This is a
standard limitation of CSV-formatted exports.

---

## 4. Dependency Vulnerability Assessment

Run the following to check for known vulnerabilities in dependencies:

```bash
pip install pip-audit
pip-audit
```

As of the last release, no high-severity CVEs were found in the pinned dependency
versions. Run `pip-audit` after every dependency update.

---

## 5. Sensitive Information Handling

| Data type | Handling |
|-----------|---------|
| Uploaded datasets | Stored in SQLite; never written to plain files; never logged |
| Session IDs | Random UUID (8-character prefix); not cryptographically secret |
| Logs | No user data is written to logs; only operation status |
| Environment variables | `.env` excluded from git via `.gitignore`; `.env.example` committed |

---

## 6. Recommendations for Production Deployment

1. Add HTTP Basic Auth or SSO via a reverse proxy.
2. Bind the Streamlit server to `127.0.0.1` and proxy through Nginx/Caddy with TLS.
3. Use a named Docker volume for the SQLite database (not ephemeral container storage).
4. Run the Docker container as a non-root user (the Dockerfile already does this).
5. Rotate the SQLite database file periodically to limit data exposure from leaked backups.
6. Run `pip-audit` before each deployment to check for new CVEs.
7. Set `STREAMLIT_SERVER_MAX_UPLOAD_SIZE` to the minimum required for your datasets.
8. Never commit `.env`, `*.db`, or uploaded user datasets to version control.
