# PROJECT_SPEC.md — Clinical AI Workspace 與 Connector

## 1. 專案定位及基準

目標：縮短住院醫師查閱院內電子病歷、整理入院/住院/出院資料、交班及術前摘要的時間；保留資料來源與臨床決策由醫師確認。不是自動醫囑、診斷或正式病歷簽署系統。

| 項目 | 基準（2026-12-21） |
|---|---|
| Workspace | v9.7.19，`main_app_v9_7_19.py`，部署入口通常改名為 `main_app.py` |
| Connector | V0.8.13，`clinical-ai-connector-v0.8.13.zip`（MV3 Edge 擴充功能） |
| 上一版 | v9.7.18 / V0.8.12 |
| 早期穩定基準 | 使用者指認 v9.6.6 / V0.7.17；不代表目前回歸測試證明完全穩定 |
| 原本本機目錄 | `C:\Coding program\ai-medical` (Windows) |
| 技術 | Python、Gradio、OpenAI Python SDK、dotenv；JavaScript/HTML/CSS、Chrome Extension APIs 與 PDF.js |
| 部署 | GitHub 與 Railway；精確遠端、分支、依賴鎖版、volume、正式變數和實際部署版號待確認 |

使用者確認根目錄 `main_app.py` 為正式 v9.7.19。Windows 工作檔 CRLF SHA-256 為 `f1e7bef13420375e59e8b2d14b7d5ff572a40553f195dca916efaa9da35c5594`。本機 core.autocrlf=true，僅將 CRLF 轉為 LF 即與 Git 19c69ef 和下列歷史 Python 雜湊相符。原 ZIP 未在本機重驗。
- `main_app_v9_7_19.py`: `e4a5f03e74c8174ebbc07a5a957c925a3de20c97e443869e34ade3744f2a7c51`
- `clinical-ai-connector-v0.8.13.zip`: `422d75804125c3487bff40f57f32317d695f431dd2fe34d5532630b1f7c3e43f`

本交接狀態術語：**已實作**＝在基準程式找到；**尚未實作**＝確定需求但無對應完整程式；**待確認**＝有程式或歷史紀錄但未實機/來源不足；**已廢棄/已取代**＝舊行為被較新決策取消。實作與實機是兩個不同維度。沒有完整舊對話、真正 Git commit 或 Railway 管理介面可審計；不從版號猜測。

## 2. 整體架構與資料流

```text
院內 Portal / 病房作業 / 急診（使用者已登入、有授權）
   │ 原有 UI 點擊 / postback / DOM、PDF 權限
   ▼
Edge Connector (MV3) — 背景服務、tab/frame 識別、各擷取器、PDF.js 本機
   ├─ 本機 job/preview/cache、進度與錯誤 ──► Workspace 頁面 bridge
   ├─ 確認/符合自動匯入條件 → record-map/record-import → Workspace
   ├─ Discharge 最新病程 → Workspace 出院日草稿/Final week events
   └─ Progress 診療醫令與生命徵象 → 本機 raw preview (目前不生成)
                                              │
                                    Python / Gradio
                       帳號、Session、Case、設定、受保護回呼
                       │                     │
                       ▼                     ▼
              使用者獨立 JSON          使用者觸發 AI 草稿
                                       OpenAI Chat Completions
                                              │
                                       格式化、核對、可編輯輸出
                                       手動複製至臨床系統
```

Connector 不需直接連 AI API 或資料庫。Workspace 一般讀取/儲存及生成是分離的；特例是匯入本次急診轉住院主訴可能呼叫 AI 翻譯（見下）。住院病歷原始擷取資料不等於最終診斷或 AI 草稿。Progress 目前僅用於發現／核對輸入資料，不能視為完整每日病程自動化。

## 3. 功能模組

| 模組 | 基準狀態、行為 |
|---|---|
| 建立/載入 Case | 已實作：病歷號、姓名、性別、年齡、狀態/日期；Active/Discharged、搜尋、同使用者 Active MRN 避免重複；Portal 基本資料可匯入。Create Case 不自動啟動病歷擷取。 |
| 擷取病歷 | 已實作：明確按鈕，個人設定、背景進度、未擷取/錯誤、按需開 Preview，首次/重新擷取分流，身分及非覆蓋檢查。實機自動匯入和畫面同步曾反覆有問題，待核對最新版。 |
| Admission Stage 1 | 已實作：病史、門診、急診、檢查、手術治療、照會、主訴、目的 → 訪談問題及入院病史/診斷整合。生成後將適合的欄位帶 Stage 2，保留手動 Copy。 |
| Admission Stage 2 | 已實作：Stage 1 來源可收合（預設收合），使用者補訪談與 PE、診斷、日期和資料，Gen Final Admission 以結構化 JSON 後端 renderer 產生模板。 |
| Handoff / 交班摘要 | 已實作：手動 Problem/Assessment/Plan 等 → 英文短交班。 |
| Weekly Summary | 已實作：手動週區間、assessment、lab、exam、prior weekly，生成週摘要和 narrative；可帶往 Discharge。舊 timeline 輸入不作獨立現行欄位。Progress 完成後改版尚未做。 |
| Discharge Note | 已實作：All weekly summaries（可空）、Final week events & timeline、Discharge Date、Course and Treatment。Connector 可擷取最新 Progress/Weekly 日期與全文；日期只是建議，醫師確認真正出院日期。最新實機待驗證。 |
| OR / OP Briefing | 已實作：手術準備、病史、檢查、用藥等手動 AI 摘要。 |
| Progress | 已實作原型：本次住院、指定日期診療醫令 I/II 群組、生命徵象/I-O/用藥及 MAR raw preview。尚未實作依醫令找出報告、前次未回報檢查、AI 生成與正式日誌。 |
| Settings | 已實作：12 類個人擷取範圍、橫向離散 slider、小→大、三群色彩、預設收合；伺服器與帳號綁定。實機換裝置/帳號隔離待確認。 |
| 儲存/UI | 已實作：手動 Save、浮動右下 Save/回頂、Enter 登入、三分鐘閒置 autosave、局部錯誤提醒，以及留存政策。 |
| 後台 | 已實作：管理帳號/搜尋、活動及 case 預覽、建立/重設/刪除等管理操作。現行敏感資料暴露問題屬 P0，不可認為安全完成。 |

## 4. Workspace 程式與重要入口

主要程式是單一大 Python 檔，包含 UI CSS/JS、prompt、資料層、Gradio callbacks、驗證與渲染。定位現行實作可從以下名稱起始（不依賴行號）：

- `default_case_record`：病例資料模型；`load_db`/`save_db`/`update_case`、`touch_case_open`、`prune_expired_cases`、`sweep_case_retention`：儲存清理。
- `register_user`/`create_session`/`validate_session`、`guarded`/`soft_callback`：帳號、登入及操作錯誤保護。
- `ask_model` 及相關 prompts；`admission_stage1`、`can_replace_diagnosis`、`render_final_admission`、`format_er_chief`：Admission 生成路徑。
- `workspace_auto_save`：自動儲存；搜尋 `portal_initial_capture`、`portal_refresh`、`his_import_log` 定位 Portal 資料首擷取、更新快照與匯入記錄。
- UI 中表示目前 case、登入狀態、progress/status bridge、Settings、各模組的元件 ID 是 Connector 契約的一部分；改 ID/事件要同步回歸。
- `STAGE1_PROMPT`、`DX_INTEGRATION_PROMPT`、`FINAL_JSON_PROMPT` 為現行 Admission 重要 prompts；舊 `STAGE2_PROMPT` 常數不等於現行生成邏輯。精確病歷規則見 CLINICAL_RULES。

### 模型與外部 API（已實作，正式環境設定待確認）

- 程式預設 `OPENAI_MODEL=gpt-6.2-sol`，為使用者考量 6.3 成本後選定。實際 API 呼叫以環境變數覆蓋為準，不宣稱 Railway 已切換。 `OPENAI_REASONING_EFFORT` 預設 `medium`；現有程式對相應模型處理 reasoning effort。若未來改模型，先確認實際 API 支援、帳戶權限、價格與資料政策，勿直接猜 model ID。
- OpenAI SDK `chat.completions.create`，`store=False`；空白或失敗回應做錯誤處理。外部 API 僅應在已核准環境處理適當資料；store=False 不代表沒有資料處理/留存義務。
- `OPENAI_API_KEY` 由環境取得；不提供值、不在程式/提示/文件或 Git 放值。
- Stage 1/最終 Admission、Weekly、Discharge、Handoff、OR 等生成都可能呼叫模型。匯入病歷本身非自動 AI 摘要，但本次 ER chief complaint 確認後如需中文轉英文，`format_er_chief` 會呼叫 AI（只送該主訴、超時後回退原文）。因此不能一概說所有匯入零 API。
- Progress raw preview 尚無 AI 呼叫或自動病程生成。

## 5. 帳號、Session、Case 與資料管理

### 現行資料層

```text
APP_DATA_DIR/
  users.json
  sessions.json
  activity_log.json
  browser_state_secret.txt       # 未提供環境 secret 時可能本機生成
  users/<username>/
    cases.json
    settings.json
```

預設 `APP_DATA_DIR=/tmp/ai-medical-data`，無持久 volume 則可能隨容器重啟/替換失去。確認 Railway volume 是否掛在這個目錄或設定指向實際持久路徑。上圖僅結構，絕不納入實際運行資料。

- 每個登入者各自的 case/settings；case 以 UUID 與 MRN 區分，記錄 name/age/sex、Active/Discharged、created/updated/last_opened/discharged、`workspace_revision`，以及 admission.stage1/stage2、weekly、discharge、handoff、or_briefing；首擷取/部分匯入 provenance、`portal_refresh` 最新更新快照、`his_import_log` 最近 50 筆。
- 舊資料相容讀取；病例更新採程序內鎖與暫存檔/原子 replace 等機制；不是資料庫，不保證多 instance 共享 volume 下的交易安全。異常 JSON 不應當成空白後覆蓋。
- 設定帳號級保存，與 Case 分開。個人化 12 類預設值在 CONNECTOR_SPEC。
- Case 載入與顯著更新維護 last opened/updated；同一使用者可以重開病例。使用者可依 Active/Discharged、關鍵字搜尋，通常更新時間排序。
- v9.7.19 14 天留存：以最近開啟/有意義更新等時間為基準，超過 14 天的 Active、Discharged 病例均可刪除；舊或無有效時間的資料先給遷移/讀取時的寬限標記，不立即無條件清除。啟動與每小時背景 sweep、讀取時惰性清理。這是 Workspace case JSON 清除，不會刪 Portal 病歷；未實作自動備份/回收桶。正式環境部署前核對政策與恢復需求；清除不必然降低 Railway RAM 費用（需量測常駐記憶體）。
- 3 分鐘閒置自動儲存：在有 dirty 變更時，使用者無活動 180 秒觸發一次；重新有活動重置，無新變更不反覆 Save；case/revision 與登入驗證，防舊狀態覆蓋；浮動 Save 仍可手動使用。切換/匯入競態待實機。
- 例外：v9.7.19 部分操作採 `soft_callback` 保留輸出（`gr.skip()`）及提示，並非保證所有意外永不出現 Gradio Error。若錯誤不得把舊資料當成功、不得誤匯入。

### Session / 管理

- 伺服器持有 Session；同帳號新的登入會使舊登入失效。Gradio browser state，受保護 callback 執行時核對 Session 和角色/target；Session 以 server 端活動為基準，預設 1 小時、最低 1 小時；定時檢查不當作延長活動。預設每 60 秒檢查，0 關閉定時器。Enter 登入；登出/切換使用者使舊 Session 工作失效。
- 管理者搜尋帳號、近期登入活動（畫面顯示最近七日，不等於已限制底層留存）、查看各使用者 case、管理建立/重設/刪除；需角色驗證。一般使用者自己的帳號改密碼和病例管理。不能認定後台權限安全已受審計。
- **P0：原始碼 `hash_password` 的測試模式直接返回明文，新建/重設有明文及 password_hash 明文欄位；有舊 PBKDF2-HMAC-SHA256 200000 次相容驗證但不是現行安全預設。後台 `admin_account_md` / `admin_account_details_json` 可暴露明文密碼和 Session token（含完整內部資料）；管理驗證存在硬編碼回退。** 不列實際帳密/值。應優先遷移強雜湊、清除明文、移除回退、token 安全儲存/遮蔽與合規管理，配合安全測試/既有使用者遷移。此文件沒有修正程式。
- 任何真實病歷及院內授權處理都需院方核准；資料隔離、存留政策、管理者可見範圍、傳輸、日誌、備份尚須治理審查。

## 6. 環境設定與部署操作

| 變數 | 程式現行預設或用途 |
|---|---|
| OPENAI_API_KEY | 秘密環境變數；不記錄值 |
| OPENAI_MODEL | gpt-6.2-sol |
| OPENAI_REASONING_EFFORT | medium |
| APP_DATA_DIR | /tmp/ai-medical-data，正式應確認持久 volume |
| PORT | 7860（Gradio listen 0.0.0.0；Railway 通常注入 PORT） |
| SESSION_EXPIRE_HOURS | 最小 1、預設 1 |
| SESSION_CHECK_SECONDS | 預設 60；0 關閉定時檢查 |
| LEGACY_TIMESTAMP_TZ_OFFSET_HOURS | 預設 0；舊資料時間遷移設定 |
| HIS_RECORD_IMPORT_ENABLED | 預設 0；只有在正式獲核准下才啟用 |
| CLINICAL_BROWSER_STATE_SECRET | browser state secret；不記錄值 |
| CLINICAL_ADMIN_USERNAME / CLINICAL_ADMIN_PASSWORD | 管理者設定；應透過安全秘密管理，不依賴不安全預設 |

使用者時區：Asia/Taipei（UTC+8），日期多採 YYYY/MM/DD；JSON 更新時間有時區；勿使用 Codex host 時區代替臨床日期。

### 本機單一版本庫

六份交接文件位於根目錄。Workspace 使用根目錄 Procfile 與 requirements.txt，Connector 使用 connector/，獨立升版。railway.json 僅監看根目錄 Python、requirements.txt、Procfile 與 railway.json。新增部署依賴需同步更新。正式服務設定及生效情況待確認。

### 歷史轉移步驟（已整理的目錄不再解壓覆蓋）

1. 備份現在 Git 工作目錄與已知穩定程式、Connector ZIP，確認沒有把真實運行資料新增到 Git。開啟 Codex Local 並選既有 `C:\Coding program\ai-medical`，不是建立空 repository。
2. 核對版本及 SHA-256。將六份 Markdown 解壓到 repository 根目錄（已有 AGENTS.md 時先人工合併其指示）。Workspace 以最新 Python 為基準；若根目錄 main_app.py 版本不同，先比較，不直接覆蓋。將最新 Connector ZIP 解壓到既有 Connector 原始碼目錄，保留 `vendor/pdfjs`（ZIP 未包含）；確認 manifest 的確在該目錄。
3. 建立本機開發分支與隔離合成測試環境，依原本 requirements/lockfile（若存在）安裝 Python 依賴；不要另猜依賴鎖版。Node 測試依各 script 要求。HIS 匯入預設關閉， mock AI，非正式資料路徑；不帶入實際 API Key / admin / patient data。
4. 在 Edge 擴充功能開發者模式載入解壓資料夾（Load unpacked），實際必須選含 manifest.json 的根目錄；改程式後 Reload、確認新版本，避免同 ID/舊版混用。只在獲核准環境中測真實 Portal；先用 mock fixtures。
5. 平時可要求 Codex：「先讀 AGENTS.md 及六份交接文件，確認本機版本和差異，不修改/部署，回報下一步。」每一次開發採增量與測試。
6. 正式部署沿用 GitHub/Railway：經使用者批准後才把完整新版 Python 作為實際入口 `main_app.py`，驗證依賴、環境及持久 volume，檢查 diff/測試與備份，依既有分支及 Railway 設定 commit/push/部署。GitHub push 可能觸發自動部署，因此需事前同意；實際 remote/branch/build/start command 需在 Local 或 Railway 另確認。
7. 部署後由使用者核對版本、帳號/設定、資料隔離、Portal 連線、生成、儲存與回歸；失敗依既有核准流程回滾至已知穩定 commit/ZIP，資料 schema/清除行為不一定可直接回滾，需備份策略。此交接未部署或修改任何環境。

## 7. 來源限制

最新兩份檔案、部分過往版號檔案及 Connector README 可取得，未取得完整舊對話逐字紀錄、完整 Git 歷史、實際 Railway 設定/正式資料保留或所有實機回報。以現行程式為準，缺漏列於 CHANGELOG/ROADMAP；不可把文件中的設計目標當成已驗證成果。
