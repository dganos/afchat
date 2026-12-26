# סביבת בדיקות בענן — Windows + NVIDIA RTX A5000 (תואמת HP Z4 G4)

מדריך להרמת מכונת Windows בענן שמדמה תחנת עבודה **HP Z4 G4 עם NVIDIA RTX A5000 (24 GB VRAM)** לבדיקת **Aristo** (`llama.cpp` + `qwen3.8-27b` + `bge-m3`), כולל התקנה והרצת בדיקות אוטומטיות בפקודה אחת.

## מפרט יעד (HP Z4 G4 + RTX A5000)

| רכיב | תחנת יעד (Z4 G4) | מה לבחור ב-VM בענן |
|---|---|---|
| **GPU** | NVIDIA RTX A5000 (24 GB GDDR6, Ampere, 768 GB/s, CUDA 8.6) | **1× NVIDIA RTX A5000 (24 GB)** (או A10G 24 GB כחלופת fallback) |
| **מערכת הפעלה** | Windows 10 / 11 (64-bit) | **Windows 10/11** או **Windows Server 2022** (VM מלא עם RDP/Parsec — לא קונטיינר Linux) |
| **CPU / RAM** | Xeon W, 32–64 GB RAM | **8–12 vCPU, 32–64 GB RAM** |
| **דיסק** | NVMe SSD | **מינימום 80–100 GB NVMe** (`Qwen3.8-27B` ~16.5 GB + `bge-m3` ~0.6 GB + Windows + build cache) |

> **הערת VRAM:** קובץ `Qwen3.8-27B-Q4_K_M.gguf` שוקל ~16.5 GB, ובזכות ארכיטקטורת Gated DeltaNet ה-KV cache ל-32K קונטקסט צורך רק ~1.1 GB ב-`q8_0` (או ~2.0 GB ב-`f16`) — כך שכל 64 השכבות נטענות במלואן ל-VRAM של A5000 (24 GB) עם ~5–6 GB מרווח ביטחון. מודל האמבדינג (`bge-m3`) רץ כברירת מחדל על ה-CPU (`-ngl 0`) כדי לא להתחרות על ה-VRAM.

---

## איפה להרים מכונת Windows + 24 GB GPU בענן (מעודכן לדצמבר 2026)

| ספק | GPU | Windows VM מלא? | מחיר משוער לשעה | יתרונות / חסרונות |
|---|---|---|---|---|
| **1. AWS EC2 `g5.2xlarge`** *(מומלץ להרמה אוטומטית)* | **NVIDIA A10G (24 GB, Ampere GA102)** | כן (Windows Server 2022 + RDP) | **~\$0.55/שעה Spot** / **~\$1.58/שעה On-Demand** | אותה ארכיטקטורה (Ampere GA102, CUDA 8.6) ו-24 GB VRAM כמו RTX A5000; זמינות גבוהה בפרנקפורט (`eu-central-1`); הרמה אוטומטית בפקודה אחת עם `scripts/provision-aws-win-gpu.mjs`. רוחב פס נמוך בכ-20% מ-A5000 (600 לעומת 768 GB/s) כך שהביצועים ב-Z4 G4 יהיו אף גבוהים יותר. |
| **2. Google Cloud `g2-standard-8`** *(חלופה אוטומטית)* | **NVIDIA L4 (24 GB, Ada Lovelace)** | כן (Windows Server 2022 + RDP) | **~\$0.95–\$1.20/שעה** (זול יותר ב-Spot) | 24 GB VRAM באירופה (`europe-west4-a`), הרמה אוטומטית עם `scripts/provision-gcp-win-gpu.sh` (דרוש פרויקט GCP עם Billing ו-GPU Quota). |
| **3. AirGPU** ([airgpu.com](https://airgpu.com)) | **RTX A5000 (24 GB)** או **A10G (24 GB)** | כן (Windows Desktop מוכן מראש) | **~\$1.55/שעה** (A5000) / **~\$1.05/שעה** (A10G) | כרטיס **RTX A5000** זהה לחלוטין ל-Z4 G4, חיבור מיידי ב-Parsec/Moonlight (הקמה ידנית בדפדפן, ללא API ציבורי). |
| **4. HOSTKEY** ([hostkey.com](https://hostkey.com)) | **RTX A5000 (24 GB)** | כן (Dedicated / VDS עם Windows Server 2022) | לפי שעה או חודשי (~€130+/חודש) | כרטיס **RTX A5000** באירופה (הולנד/גרמניה — latency נמוך מישראל). |

> **ספקים שלא מומלצים כרגע:**
> - **TensorDock** — נרכשה והתמזגה לתוך Lightning AI; בסוף 2026 מלאי ה-GPUs שלה ריק ברובו ויש דיווחים רבים על כשלי הקמה — לא להפקיד כסף.
> - **RunPod / Vast.ai** — קונטיינרים של Linux בלבד (אי אפשר לבדוק עליהם Windows Electron / NSIS / DLLs של `llama.cpp`).
> - **Paperspace (DigitalOcean)** — סגרו את תבניות ה-Windows למשתמשים חדשים.

### הרמה אוטומטית מהטרמינל

- **AWS EC2 `g5.2xlarge` (פרנקפורט, Spot):**
  ```bash
  export AWS_ACCESS_KEY_ID=...
  export AWS_SECRET_ACCESS_KEY=...
  node scripts/provision-aws-win-gpu.mjs --region eu-central-1 --spot
  ```
- **Google Cloud `g2-standard-8` (אירופה):**
  ```bash
  bash scripts/provision-gcp-win-gpu.sh --project <GCP_PROJECT_ID> --zone europe-west4-a --spot
  ```

### הכנת המודלים להלבנה (תיקייה ≤ 10 GB, קובץ ≤ 2 GB)

```bash
python3 scripts/package-for-halbana.py --download
```
מייצר תחת `dist/halbana/` תיקיות `batch_01/`, `batch_02/`, `batch_03/` שכל אחת מהן קטנה מ-10 GB וכל קובץ בה קטן מ-2 GB, יחד עם `SHA256SUMS.txt` ו-`reassemble.bat` לאיחוד ואימות אוטומטי ב-Windows המנותק.

---

## הקמת סביבת הבדיקות על ה-VM (פקודה אחת)

לאחר שפתחתם מכונת Windows והתחברתם ב-RDP / Parsec:

1. התקינו **Git** ו-**Node.js LTS** (אם לא מותקנים — דרך `winget`):
   ```powershell
   winget install -e --id Git.Git
   winget install -e --id OpenJS.NodeJS.LTS
   ```
   *(פתחו חלון PowerShell חדש כדי ש-`git` ו-`node` יהיו ב-PATH.)*

2. שכפלו את הריפו והריצו את סקריפט ההתקנה והאימות האוטומטי:
   ```powershell
   git clone https://github.com/dganos/afchat.git
   cd afchat
   powershell -ExecutionPolicy Bypass -File scripts\setup-win-a5000-test-env.ps1 -Verify
   ```

הסקריפט מבצע אוטומטית:
- בדיקת חומרה ודרייבר (`nvidia-smi`, VRAM, RAM, מקום בדיסק).
- הורדת הגרסה העדכנית של `llama.cpp` ל-Windows עם **CUDA 12.4** (`llama-server.exe` + `cudart` DLLs) לתוך `resources\llama\`.
- הורדה (עם תמיכת resume) של **`Qwen3.8-27B-Q4_K_M.gguf`** ושל **`bge-m3-Q8_0.gguf`** לתוך `resources\models\`.
- יצירת מסמך בדיקה בעברית ב-`resources\documents\` (אם התיקייה ריקה).
- `npm install` + `npx next build`.
- הרצת סקריפט הבדיקה מקצה-לקצה (`scripts/verify-a5000-e2e.mjs`):
  - טעינת `qwen3.8-27b` על ה-GPU ומדידת זמן עלייה וצריכת VRAM ב-`nvidia-smi`.
  - בניית אינדקס אמבדינגים דרך `bge-m3` (`POST /embeddings/build`).
  - שליחת שאלה בעברית ל-`POST /chat` ובדיקת tool calling + סטרימינג תקין.
  - הרצת `POST /speedtest` ומדידת קצב יצירה (`tok/s`).
  - בדיקת `POST /compact`.

## הפעלה ידנית ובניית מתקין Windows

- **הפעלת אפליקציית הדסקטופ (Electron):**
  ```powershell
  npm start
  ```
- **הרצה חוזרת של בדיקת ה-E2E בלבד:**
  ```powershell
  node scripts/verify-a5000-e2e.mjs
  ```
- **בניית קובץ ההתקנה (`Aristo-Setup-*.exe`) על ה-VM:**
  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts\build-windows-on-windows.ps1 -SkipModels
  ```
- **כיבוי אוטומטי אחרי שעה של חוסר שימוש (מניעת עלויות GPU מיותרות):**
  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts\install-auto-shutdown.ps1 -IdleMinutes 60
  ```
  מתקין Scheduled Task (`AristoAutoShutdownIdle`) שבודק כל 5 דקות פעילות RDP, ניצול GPU (`>= 5%`), עומס CPU (`>= 15%`) ותהליכי בנייה/הורדה, ומכבה את ה-VM (`Stop-Computer -Force`) לאחר 60 דקות רצופות של חוסר פעילות. להשהיה זמנית: יצירת `C:\ProgramData\Aristo\disable-auto-shutdown`.

