# CVAT + Nuclio + SAM2 (Host FastAPI) — Full Local Setup (Windows 10/11, From Zero)

This repo documents a working local workflow:

* **CVAT** running locally (Docker Compose)
* **Nuclio** (serverless) running locally (Docker)
* **SAM2 HTTP service** running on the **Windows host** (FastAPI/Uvicorn)
* CVAT **AI Tools → Interactor** calls Nuclio → Nuclio forwards to host SAM2 → returns **mask** (optionally convert to polygon in CVAT UI)

**Architecture**

```
CVAT (Docker) → Nuclio function (Docker) → SAM2_URL → Windows host SAM2 service
                                                http://host.docker.internal:9011/infer
```

---

## Prerequisites (Fresh PC)

### Required

* Windows 10/11
* Docker Desktop (WSL2 backend enabled)
* Python **3.10.x** (recommended)
* (Optional) Git (recommended for cloning SAM2 repo)

### Notes on Python 3.10 installers

Python **3.10.13+** release pages may say **“No installers”** (security-only, source-only).
For Windows `.exe` installer, use **Python 3.10.11 (64-bit)**.

---

## Repo Layout (example)

```
cvat/
  cvat_src/                          # CVAT compose project
  box2mask_sam2.py                   # FastAPI SAM2 host service
  segment-anything-2/                # SAM2 repo (cloned)
  .venv310/                          # Python venv
  README.md
```

---

# Step 0 — Start CVAT + Nuclio (Docker)

Open PowerShell:

```powershell
cd C:\Users\<YOU>\Desktop\cvat\cvat_src
```

Start CVAT + serverless (Nuclio) using the serverless compose:

```powershell
docker compose -f docker-compose.yml -f components/serverless/docker-compose.serverless.yml up -d
```

Verify Nuclio is running:

```powershell
docker ps | findstr /i nuclio
```

Expected: containers like `nuclio`, `nuclio-dashboard` (names vary by version).

Access:

* CVAT: `http://localhost:8080`
* Nuclio Dashboard: `http://localhost:8070`

---

# Step 1 — Install Python 3.10 (Windows Host)

### Recommended installer

Install **Python 3.10.11 (64-bit)** and make sure you check:

* ✅ Add python.exe to PATH

Verify in a *new* PowerShell:

```powershell
python --version
pip --version
```

Expected: `Python 3.10.11` (or another 3.10.x) and pip version.

---

# Step 2 — Create a Clean Virtual Environment (Avoid “wrong user path” issues)

From repo root:

```powershell
cd C:\Users\<YOU>\Desktop\cvat
python -m venv .venv310
.\.venv310\Scripts\activate
python -m pip install -U pip
```

### Common fresh-PC pitfall: venv created under a different Windows user

If activating venv causes errors like:

* `No Python at 'C:\Users\<OTHER_USER>\...\python.exe'`

Fix by deleting and recreating venv under the current user:

```powershell
deactivate
rmdir /s /q .venv310
python -m venv .venv310
.\.venv310\Scripts\activate
```

---

# Step 3 — Install SAM2 + Host Service Dependencies

### 3.1 Install service deps

```powershell
pip install fastapi uvicorn opencv-python-headless numpy requests
```

### 3.2 Install PyTorch (CPU is fine)

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

### 3.3 Install Hugging Face Hub (required for `from_pretrained`)

This is required or you’ll get:

* `ModuleNotFoundError: No module named 'huggingface_hub'`

```powershell
pip install huggingface_hub safetensors pyyaml
```

### 3.4 Install SAM2 (Segment Anything 2)

If you don’t have the repo locally:

```powershell
git clone https://github.com/facebookresearch/segment-anything-2.git
cd segment-anything-2
pip install -e .
cd ..
```

If you don’t have Git, download the repo zip from GitHub, unzip to `segment-anything-2/`, then run `pip install -e .` inside it.

---

# Step 4 — Start SAM2 HTTP Service (Windows Host)

From repo root (where `box2mask_sam2.py` lives):

```powershell
cd C:\Users\<YOU>\Desktop\cvat
.\.venv310\Scripts\activate
python -m uvicorn box2mask_sam2:app --host 0.0.0.0 --port 9011
```

On first run, SAM2 weights may download (CPU fallback is OK).

Verify health in a **new** PowerShell:

> PowerShell’s `curl` is `Invoke-WebRequest`, so use `-UseBasicParsing`.

```powershell
curl -UseBasicParsing http://localhost:9011/health
```

Expected: HTTP 200 and JSON like:

```json
{"ok": true, "model_id": "...", ...}
```

---

# Step 5 — Verify Docker → Host Connectivity (Nuclio → SAM2)

Nuclio runs inside Docker, so it must reach the host service via:

* `host.docker.internal`

Test from the CVAT network:

```powershell
docker run --rm --network cvat_cvat curlimages/curl:8.5.0 `
  -sS -o NUL -w "%{http_code}`n" http://host.docker.internal:9011/health
```

Expected output: `200`

If not 200:

* Windows firewall may block 9011
* SAM2 service not listening on `0.0.0.0`
* Wrong Docker network name (check with `docker network ls`)

---

# Step 6 — Deploy Nuclio Function (SAM2 Proxy)

Your function lives at:

```
cvat_src/components/serverless/sam2_proxy/
  function.yaml
  main.py
```

## Critical discovery requirement (fresh-PC gotcha)

CVAT typically scans Nuclio **project = `cvat`**.
If you deploy your function into Nuclio **project = `default`**, CVAT may not show it.

### 6.1 Create Nuclio project `cvat`

Nuclio UI → **New Project** → name: `cvat`

### 6.2 Deploy the function into project `cvat`

Nuclio UI:

1. Switch project to **cvat**

2. **New Function → Import**

3. Import the `sam2_proxy` folder (or `function.yaml`)

4. Set env var:

   * `SAM2_URL = http://host.docker.internal:9011/infer`

5. Deploy

After deploy: you should see **Projects → cvat → sam2-proxy**.

### 6.3 Verify CVAT can reach Nuclio

From `cvat_server` container:

```powershell
docker exec -it cvat_server bash -lc "curl -sS http://nuclio:8070/api/projects | head"
```

Expected: JSON listing projects (including `cvat` / `default`).

---

# Step 7 — Make CVAT Show the Interactor

Restart CVAT server to refresh serverless discovery:

```powershell
cd C:\Users\<YOU>\Desktop\cvat\cvat_src
docker compose restart cvat_server
```

Then in CVAT UI:

* Open a task → open labeling UI
* **AI Tools → Interactors**
* Select: `SAM2 (Local Proxy)` (name depends on function annotations)
* Option: enable **Convert masks to polygons** if desired
* Run interaction

---

## Debugging (Fresh-PC Issues We Actually Hit)

### A) “No installers” on Python 3.10.13 page

* You downloaded source tarball, not Windows installer.
* Fix: install **Python 3.10.11 (64-bit)** and check **Add to PATH**.

### B) venv activates but python disappears / points to another user

Symptom:

* `No Python at C:\Users\<OTHER_USER>\...\python.exe`

Cause:

* `.venv` was copied from another machine/user, or created with a different user path.

Fix:

* `deactivate` → delete `.venv310` → recreate with current user’s Python.

### C) `ModuleNotFoundError: No module named 'sam2'`

Fix:

* Clone/install `segment-anything-2`:

  * `pip install -e .` inside the repo

### D) `ModuleNotFoundError: huggingface_hub`

Fix:

* `pip install huggingface_hub safetensors pyyaml`

### E) Nuclio deploy successful but CVAT shows no AI tool

Most common cause:

* Function deployed under Nuclio project `default`, but CVAT scans project `cvat`.

Fix:

* Create project `cvat` in Nuclio UI
* Deploy function into `cvat`
* Restart `cvat_server`

---

## Quick Repro Checklist (From Zero)

1. Docker: `docker compose -f docker-compose.yml -f components/serverless/docker-compose.serverless.yml up -d`
2. Install Python 3.10.11 (64-bit), add PATH
3. Create venv + install deps
4. Install `segment-anything-2` (`pip install -e .`)
5. Start SAM2 host: `uvicorn ... --port 9011`
6. Verify `localhost:9011/health` and Docker→host health
7. Nuclio: create project `cvat`, deploy `sam2_proxy` function with `SAM2_URL`
8. Restart `cvat_server`, check CVAT → AI Tools → Interactors

---

If you want, paste your **`sam2_proxy/function.yaml`** (annotations section) and I can add a small “Known Good Annotations” block so anyone can confirm the exact keys CVAT uses to display it in the UI.
