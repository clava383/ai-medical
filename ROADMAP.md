# ROADMAP.md — 交接後開發計畫

基準 v9.7.19 / V0.8.13（2026-12-21）。此為建議排序，**不是同意 Codex 自動開發、修改、部署或存取資料**。使用者下一次明確要求後，再選 milestone 做增量修改。以資料安全及臨床正確性優先；改善效能不可造成資料漏讀。

## 1. 狀態總覽

| 項目 | 狀態 |
|---|---|
| 既有 Admission / Weekly / Discharge / Handoff / OR | 已實作；臨床與實機需覆核 |
| 帳號、後台、設定/個人範圍、Session、儲存 | 已實作；有安全缺陷與隔離待確認 |
| 14 天清除及三分鐘 autosave | 已實作；留存政策、競態、節省 memory 效果待確認 |
| Timeline／PDF／ER 照會等主要來源 | 已實作，經先前多輪修正；最新版回歸待確認 |
| 初次背景匯入/重新擷取補空白/手動 snapshot | 已實作，最後實機完整同步待確認 |
| Discharge 自動帶最新進度紀錄 | 已實作，曾失敗，修正後完整實機待確認 |
| Progress 預計日診療醫令 I/II | 已實作、前一版使用者回報讀取正確 |
| Progress 生／I/O／處方／MAR | 已實作初版，I/O 等實機待確認 |
| Progress 各類報告／previous pending 檢查與 AI 生成、前次病程增量 | 尚未實作 |
| Weekly 新介面、與 Progress 共用 | 尚未實作，等 Progress 成熟 |
| Timeline 檢視由 1Y 真正縮窄、調整更多設定 | 尚未實作 |
| 原始門診/住院去重、routine admission 自動排除、原始文本濃縮、AI 預先摘要、原始/簡化分離 | 已明確暫不實作；不是接下來的任務，須重新討論 |
| 反向自動寫入 Portal | 尚未實作／未授權；後續另討論，不做自動醫囑/送簽 |
| 正式部署及完整安全審核 | 尚未完成，本次交接不部署 |

## 2. P0：安全及環境治理（優先於正式部署或擴大真實資料使用）

這些問題是交接讀取最新版 Python 時辨識，**不是此次修改成果**。

1. 帳號及 Session：目前新建/重設密碼明文、password_hash 實際明文、admin 可看到敏感明文/Session token、存在硬編碼管理員回退。制定安全雜湊與 legacy 遷移（使用適當成熟 library、安全參數、salt）、不保留 plaintext、管理員透過正式 secrets 配置、不顯示原始 token/password，token 撤銷/到期與最小權限，必要時在核准流程中重設/輪換。先用合成帳號測試舊資料讀取、登入、reset、並行及 admin；不能未經同意修改真實帳號或憑證。不要在 issue 貼實際 secret。
2. 核對院方核准用途、資料流、外部 AI 及 server 儲存位置、存取控管、後台審核、保留/刪除/備份。HIS 匯入開關預設關；無核准保持測試與合成資料。store=False 不是合規證明。
3. 區分 production、local dev、mock fixtures。GitHub/Railway 的環境變數、volume、啟動命令、分支/自動 deploy 是否啟用需確認，從不直接把正式 APP_DATA_DIR 複製到測試。保留 .gitignore 和 secrets policy。
4. 後端 JSON 資料安全：單程序鎖不等同多 instance 正確；測並發寫入、檔案損毀、磁碟空間、跨帳號 isolation、14 天清理與必要恢復、Session 失效，避免 expired case 意外 resurrect。不要為節省 RAM 直接刪更多臨床資料。
5. 建立威脅模型與測試：錯誤 MRN/episode、舊文件、iframe、跨 origin、session token、惡意 DOM/病歷 prompt injection、超大 PDF、外部 API 錯誤、重複就診、多 tab、使用者切換。不要以隱藏 UI 當身份驗證；實際 server 必須拒絕。

P0 驗收：只有合成資料、無 plaintext / fallback / 不必要 token exposure，權限/遷移/回滾測試完成；真實環境更改必須使用者及院方核准，不能自行部署。合規要求以實際院方/政策為準。

## 3. P1：確認現有版本與修正已知缺漏

### A. 最新版回歸，先不要加新模組

- 確定 Workspace v9.7.19 與 Connector V0.8.13 確實被載入（舊實機曾顯示 v0.8.2，需確認只啟用一份、更新原資料夾、保留 vendor、重新整理）。測建立 Case 不擷取、按一次擷取、進度、停止與背景、無錯自動、錯誤人工、真正成功 ack。
- 最上面本次住院無完成出院病摘一定不當缺漏；另一個歷史住院無病摘仍警告；不同 MRN/日期/權限不能因「第一筆」放行。首擷取與刷新 snapshot、Stage 1/2 空白自動補、已手改欄位保護、手動核對已保存 snapshot、同時 stage generation/autosave。
- 不同使用者 Settings 固定 12 類，儲存→登出→重登→另一瀏覽器/電腦；OFF、最小/最大 date range、住院以 discharge、手術開始、化療 tooltip、multi-date LAB、邊界日期。ER OFF 無 consult，2Y/4Y 高效、安全。
- 原需求 Timeline 早→晚，但最新版 `record-map.js` 的 Admission 原始 mapping 特意依 discharge **新→舊**（為辨識最新完整出院病摘），OPD/ER 早→晚，其他 exam 依日期/類別。這是交接發現的需求與實作可見差異，而不是已修正。未來可將「找最新出院診斷」與「呈現歷史住院排序」分開，用 regression tests 確保 latestAdmission 判斷不壞，先確認使用者希望各欄一致早→晚。
- 對比每類擷取原文/日期/缺漏；PDF >30 page、缺 ID/日期、受限、Culture # 菌株無藥敏；同日多次急診、會診窗重用、返回病房。實機看 Edge 開在 Workspace 左/右、原生搶前景與背景休眠；監測是否讀舊患者。
- Clinic output：在合成測試中驗入院目的相關慢性疾病 Active、無碼、Nil/ICU header、OPD minor symptom、已存在 diagnosis 保護、medication/status post 更新和去重、PE *** 正前方、模板不被改動、other/Genitalia、正常 TPR 與 Grossly normal、CXR 無報告只 draft、Lab 缺值組移除、Active plan 精簡及有內容。修 `FINAL_JSON_PROMPT` `other` 與舊 closest-slot 指令的衝突；保持使用者最新決策，確認 JSON renderer 不丟未分類 PE。 
- PE/ROS 等模板 default 不當成已確認體檢；用具名來源核對。ER 中文 CC 翻譯與 no API 聲明的特例需清楚 UI 和實際政策。不得因 UI 方便誤中自動提交 AI 或占位文字。
- Discharge 最新 Progress/Weekly 選取：多 case 重用、列表是否新、勾選前後 note、date/time 和住院日期、完整 textarea、失敗保留原欄、實際 discharge date physician 核對。歷史「未找到重新載入『程』」需真實頁證；不要寫入 Portal。
- 3 分鐘 idle 一次：重置、case switch、logout、手動 Save、長 AI response、過期 Session、舊 revision；浮動按鈕、Error 單項提示、14 天邊界與舊日期 grace、active/discharged 一起核對。備份/留存政策先明確；未核准不要用真實病例測清除。
- 身份/權限錯誤不被 UI 假承諾消失，捕捉失敗 callback 仍可修正繼續。Cases read/write/retention 需量測，不能只看使用者誤以為節省 RAM。 

驗收：記錄「已通過的模擬」與「使用者本人已實機確認」分開；遇到未支援 HTML 提供去識別化 selector/樣式，不要分享 private URL/Session。正式部署以 P0、授權及使用者測試通過為前提。

### B. Progress 新原始資料（使用者指定先做這段）

- 第一項已確認 V0.8.12 診療醫令。V0.8.13 將面板分名稱改 I/II，不能限縮抽血或影像。下一步依使用者實機回報驗證「生」：顯示處方、I/O、全部相關藥物類別、MAR、初版 raw capture。
- 提供核准的去識別化 DOM：真實 I/O 勾選後表格、嵌入文件、SVG timestamp/axis、藥物與 MAR 狀態/暫停、用藥種類、瓶/劑量與 route。先確認 raw retrieval 準確，不對臨床結論作猜測，不根據圖像 relative x 認定日期。
- 每次只加/修小組功能，不破壞 Admission、Discharge、原有 Timeline。核對當日與同一住院；raw Preview 不保存真實 Case。準確讀取先於 AI 生成。  

## 4. P2：Progress 報告導向與每日病程（已確認需求，尚未完成）

按使用者規劃分段開發：
1. 建立標準化原始 order 資料，含查詢日期、類型、檢體、request sheet、status/stage、預計時間、source；當日 PlanDate 與之前**未出結果**的檢查作工作清單，直到有真實結果或明確取消。暫不固定以醫令區 I/II 分類，只按實際來源判定。保留查詢時點、不要把 order=performed=result；未回報要能追蹤。
2. 使用者之後提供報告 HTML，逐類實作「醫令 → 對應已做檢查 → 報告」，例如 LAB 數值/單位、Culture/藥敏、Imaging impression、EKG 等其他檢查。尚不知報告頁面的標記和連結，不憑空寫 selector；先取明確單號/時間/檢體、唯一病人和住院 episode，窄範圍查已授權資料，結合既有 Timeline 程式而非重寫。
3. 對 Pending 做可覆核狀態機：已下單/待執行/執行/報告未出、報告完成、有取消或無法核對、超時/權限錯誤分別處理。結果不唯一停止，無誤配；不要把缺資料當 Free、room air 或陰性。
4. 輸入 UI 先參考 Weekly：指定日、既有 Admission Diagnosis/PE、先前 Progress、當日原始 event/history、labs/Abx/culture/O2/image、nutrition/line/inotropes、Plan、人工補充、raw preview（已/待取/需核對）、可選擇適當摘要輸入。此欄位方案是文件建議，須使用者定稿；不增加過多冗餘欄位。個人化保存、病例 episode/date scope、provenance、人工修改保護後再選資料模型。
5. 確認原始資料準確後，再實作 Progress AI 生成，嚴格依 CLINICAL_RULES §6。Subjective 留空；Diagnosis 先完整帶 Admission 後增量整合；Event 自入院起每天重點；Labs 每週/變化；Abx current/historical、Culture/O2/Image/PE/Nutrition/Line/Inotropes；Plan 綜合前日不隨意改。每次生成都保留可覆核、可手動修正草稿。
6. 日期範圍擴展、連續天 progress、資料處理效能、回歸；Weekly 下一階段可共用已核對的資料和已生成 progress，簡化輸入，避免每天同一深度掃全病史。Discharge 可用已保存 weekly，繼續保持最新末週原文及真正出院日核對。不要先修改 Weekly，避免目標格式在 Progress 開發中改變。
7. 若未來要「反向自動帶入正式病歷」，另開設計/授權，明確醫師確認、稽核、欄位 mapping 與安全邊界；不能藉既有 read-only scopes 自動寫入/簽署。

## 5. P3：效能、使用體驗與版本節點

原始長期版本計畫是 V0.8.1 改 Timeline 顯示範圍/效能、V0.8.x 多個設定、V0.9 整體效能與 Token、V1.0 安全/穩定全流程。實際 v0.8.1 已做 Refresh，數個 .8.x patch 加了其他功能，故**功能規劃保留但不回填已用版號**。以下建議，不是發行承諾：

- 下一 patch 可用 Workspace v9.7.20 / Connector V0.8.14（只修改哪方就升哪方）；先安全、實機已知問題，再 Progress 報告。
- Timeline 真的縮短顯示（OFF 全排除，短期類別按 max range）需先測多日資料、住院 discharge date 與 tooltip 邊界；目前 min 1Y 仍存在，不要為縮短造成漏件。可以量測各步 wait、iframe/PDF 解析、tooltip、網頁 postback、重用的時間；維持資料完整性。
- 背景 concurrency：限流、可停止、避免重複開 tab，保守串行同一 postback 競態的部分，對確定獨立且同 MRN 的工作才考慮並行。保留現有頁面驗證、完整 Preview、錯誤分類。
- Token 與 API：以實際輸入/輸出 tokens、耗時、成本、錯誤率和 clinical quality 建 baseline；減重複 system overhead、必要時選更適合任務的模型（明確核准），不預先以 AI 濃縮原始病歷、不默默丟舊紀錄。模型費率及功能變動需查官方文件，非交接猜價格。
- Railway memory：分別監測 Python 常駐 RAM、Gradio queue/Session/case snapshots、JSON load 大小、PDF 在本地而非 server、AI request 物件與 GC 等；14 天清理減少存儲/載入量，不一定減常駐 RAM。若後續要按需載入/資料庫、分離 data cache、限制 log、更新依賴，先測隔離、資料遷移與恢復，不擅改正式 volume。
- 設計更完整的 regression fixture、單元/整合、錯誤回放、前端 UI 自動化；用 mock hospital DOM/自有資料，不上傳真實病歷。
- V0.9：整體效率、操作及成本量測/優化；V1.0：安全與穩定性、端到端、資料/臨床驗證及院方治理。不應把已發現 P0 安全缺陷拖到 V1.0 再修。

## 6. 暫停/已取代與仍需問使用者的決策

- 暫停：OPD/Admission 原文去重、routine admission 篩掉、全病歷濃縮、AI 預摘要、原始/簡化分離。可能日後重議，但現在不是 backlog 自動做。
- 已取代：create auto、preview 自動跳出、錯誤仍自動匯入、硬靠快捷鍵或分頁位置、PE 尾端星號、單純複製門診診斷、醫令區限定抽血/影像，具體 CHANGELOG。
- 仍需確認：實際 repo/remote/deps/volume、正式模型與帳戶政策、14 天留存/恢復、最新全流程實機、I/O 真實格式、報告頁 path/DOM 及 identity、Progress UI 最終欄位和儲存、前日計畫來源與 Pending 定義。不要在欠缺原始資料時補造具體 selector/臨床規則。
- 已掌握來源缺漏：較早完整對話、精確 patch 歷史、真實 Git/部署，以及某些實機驗證結果不可取得。不要聲稱完整歷史可再現；新證據取得後更新這六份文件/測試。
