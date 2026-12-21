# CONNECTOR_SPEC.md — Clinical AI Connector V0.8.13

正式原始碼位於同一 Git repository 的 `connector/`。Edge 載入此目錄。保留本機 vendor/pdfjs，另機須另備。104 個檔案（排除 vendor）基準 SHA-256 為 `7e0c6168155909cc0ad224fa631a61361d1a90aa51a61f1d3505d09dc01a9e36`。依以 / 分隔的相對路徑區分大小寫升序排列，每行為原始位元組 SHA-256 小寫十六進位、兩空格、路徑及 LF，對完整 UTF-8 清單再做 SHA-256。

## 1. 架構、配對版本與安全邊界

基準檔案 `clinical-ai-connector-v0.8.13.zip`，配對 Workspace v9.7.19。Microsoft Edge Chromium Manifest V3。這是院內已登入、已授權頁面的本機讀取輔助，不是透過私有 API 繞開權限的 scraper，不是正式病歷寫入工具。

| 檔案/群組 | 現行職責（已實作） |
|---|---|
| manifest.json / background.js | MV3 service worker、註冊來源、Portal/Workspace message、tab orchestration、擷取 job |
| popup.html/js/css、bridge.js、workspace.js | 來源核准/連線、Workspace bridge、觸發與本機通訊 |
| extract.js | 病人基本資料、Portal 頁面資料讀取及相關辨識 |
| timeline.js / timeline-background.js | EMR TimeLine、日期提示、Stack、掃描及各紀錄處理 |
| examination.js | LAB/Culture、影像、病理及已支援檢查 HTML/PDF 報告 |
| pdf-source.js / pdf-parser.mjs / background-pdf.js / pdf-offscreen.html,mjs | PDF 授權來源辨識、本機 PDF.js parse、offscreen 文件與 background |
| er-consult.js / er-test.js / er-test-preview.js | 急診照會導航、對應病人/就診/醫囑、內容及獨立測試 |
| record-map.js / record-import.js | 將擷取結果映射 Workspace 欄位、組 payload、匯入握手及核對 |
| workspace-status.js / workspace-status-data.js | Workspace 進度條、錯誤、統計、已儲存與未匯入狀態 |
| capture-cache.js / foreground-guard.js | job/session 暫存、Edge 原生頁面搶前景時盡量維持使用者頁面 |
| preview.* | 原始擷取完整 Preview、人工核對、手動匯入/停止 |
| discharge.js | 從住院最新 Progress/Weekly 取日期及全文 |
| orders.js / vitals.js | Progress raw prototype：預計日醫令與生命徵象、處方、I/O、MAR |
| tests/、mock_*.html | 模擬 Chrome API/DOM、workflow/range/identity 等測試（使用合成資料） |
| install_pdfjs.cmd/.ps1 | 已有 PDF.js 依賴安裝流程；更新時優先保留原 vendor |

manifest 權限 activeTab、scripting、storage、offscreen；optional host permissions 支援 http/https 廣泛 pattern，而實際頁面來源必須先由使用者登記/核准，依程式的來源與頁面型態檢查。廣泛 optional pattern 不代表任意網站已允許或合規；不擴權。更新 ZIP 內**未包含 `vendor/pdfjs`**，必須保留目前已裝資料夾。不要重新開發正常擷取器或替換為外部 PDF 服務。

## 2. Portal 主頁與視窗導航

三個主頁（主機名可保留，禁止紀錄私有 query / SESSION token）：

| 主頁 | 網域／已知路徑 |
|---|---|
| 病房作業 | ihisaw.ntuh.gov.tw；`/WebApplication/InPatient/Ward/OpenWard.aspx` |
| Portal 首頁 | portal.ntuh.gov.tw；`/General/NewRedirect.aspx` |
| 急診醫療 | ehisaw.ntuh.gov.tw；依 Portal 原生選單進入，精確所有頁面路徑不在本交接擅自補造 |

三者以 Portal 首頁為中心：
- 病房作業 → Portal 首頁：左上角 PortalImg。
- Portal 首頁 → 急診醫療：hover「醫療系統 → 急診系統 → 急診醫療」。
- 急診醫療 → Portal 首頁：右上角 Portal 連結。
- Portal 首頁 → 病房作業：hover「醫療系統 → 診間病房 → 病房作業」。
- 不依賴紅色快捷鍵（不是每人都有）；不另外複製病房作業分頁；只在既有授權 tab 中以原生導航/事件進行，不能自行組 Session URL 或藉 redirect 越權。
- EMR TimeLine、急診會診、病程「程」、診療醫令「診」、生命徵象「生」是獨立原生視窗或 tab，後續案件可重用同一頁並重新載入；不是主頁。Edge 可能在 Workspace 右側開新 tab，且可能多個同時存在。
- **已實作**：不以 tab index、active、opener ID 當唯一識別；核准來源+正確頁面型態+點擊後新 document 或確認 DOM 更新+病歷號及相關 episode/date；候選多個不唯一、舊頁未更新、身分或日期衝突則停止，不讀其他病人。ASP.NET postback/iframe 必須等必要更新，不用單純固定 sleep 判成功。
- 背景擷取不主動切前景、建 Preview 或移動分頁；Portal 原生視窗搶前景時 foreground guard 若仍為被搶的視窗，恢復最近適當非 Portal 使用者分頁；使用者已自行換到別處不搶回。瀏覽器原生視窗重用和分頁休眠尚待多環境實機驗證。擷取時使用者可切其他頁，不建議改同一 Portal 查詢狀態或換目標 Case。
- 完成 ER consult 後主頁回病房作業，背景 job 回報 Workspace；正常流程不跳 Preview，僅人工按「開啟 Connector Preview」。

## 3. 個人化設定與時間規則

Workspace Settings 帳號級 `settings.json`，每次擷取使用已儲存 snapshot。可選 **OFF、1W、2W、1M、3M、6M、1Y、2Y、4Y**（左小右大），UI 橫向離散 slider 與時間軸一致色彩三群組，預設收合。

| 群組 | 類別 | 預設 |
|---|---|---|
| 門急住 | Admission | 6M |
| | OPD | 1Y |
| | ER | 1Y |
| 手術/處置 | Surgery | 1Y |
| | Catheterization | 1Y |
| | Chemotherapy / Radiotherapy（Oncology） | 1Y |
| 檢驗/檢查 | LAB / Culture / Anti | 6M |
| | Imaging（含核醫、超音波及心超） | 6M |
| | EKG | 6M |
| | Pathology | 1Y |
| | Endoscopy | 6M |
| | Others（僅已支援類型） | 6M |

- ER OFF 同時略過 consult；consult 不做獨立 range，只查最新一次符合規則的 ER。
- V0.8.13 仍使用最少 1Y 顯示窗口，個人設定最大範圍需 2Y/4Y 才切換；Stack Items 確保事件展開。實際採各類別 range 篩選，不表示每人都讀一年。改成真正更窄顯示範圍是尚待改進，不能造成多日期事件漏失。
- OFF 在佇列前排除，優先 EMR TimeLine tooltip 時間；術式用「手術開始」，化療用 tooltip 開頭日期，住院以出院日判斷過去已完成住院範圍（非 admission date）。LAB/病理等多日時若保守需讀報告後判定。無可靠日期不直接丟，保留適當 warning/人工核對。時區依台灣日期。使用者要求所有病歷 timeline 由早至晚；現行 OPD/ER、exam/treatment 依日期排序，但 record-map 中 Admission 歷史 raw mapping 按 discharge 新→舊以便辨認最近出院診斷，屬實作差異（見 ROADMAP）；不要在未確認和測試時直接調整其排序。頁面列表的最新第一筆不等於結果排序。
- 本次尚未出院的住院項目無 completed discharge 當正常略過。v0.8.10 起第一筆經身份、新 iframe 等核對後 `timeline_no_completed_discharge` 正常略過，第一筆某 pending admission 日期未明支線亦不列缺漏；只有符合原先日期核對的結果才能填 admission date（不造日期）。「第一筆」不能成為略過其他身分/權限問題的充分理由。其餘歷史住院沒有可靠完成病摘、權限不明、時序衝突仍提示；注意多次住院/轉院的例外需實機測試。
- 目前無原始住院/門診去重、routine admission 自動排除、AI 預先摘要、原始資料與簡化展示兩份版本。不得在效能改善中偷偷新增。

## 4. 各類擷取來源與關鍵核對（已實作）

| 類別 | 來源／資料與特殊處理 |
|---|---|
| 基本資料 | 病房作業 MRN 查詢及病人表頭，核對姓名/年齡/性別/住院資訊。明確 MRN 不符立即停止。 |
| Admission | Timeline 住院病摘 / 過往 completed discharge；出院診斷、住院史、過往病程，依出院日期篩選。當次未完成是正常例外，取得 admission date 才填。 |
| OPD | Timeline 門診 HTML，日期、醫師、主訴、病史、診斷及處置等；不得丟同日期多筆。 |
| ER | Timeline 急診 HTML（急診記錄與醫囑），不同時間類型辨識，最新符合條件的 ER 醫囑可能觸發照會。 |
| Surgery | 原手術報告（包含支援 PDF），時間採手術開始，保留完整重要術式。 |
| Catheterization | 導管處置報告；已支援 PDF，依實際文件內容及事件日期。 |
| Chemotherapy | 化療紀錄／PDF，日期優先 tooltip 開頭日期，保留療程及給藥資訊原文。 |
| Radiotherapy | 放療評估 PDF，亦支援 HTML 放射記錄摘要；只擷取目前選中且已核對療程，不讀 dropdown 中舊療程。 |
| LAB | 一般檢驗 HTML，保留實際 item、value、units、時間等，同一事件可能多日期。 |
| Culture / Anti | 同檢體+菌株標籤/編號配對，含 # 與直接表頭編號。每菌株無相應藥敏 →「沒藥敏（此報告未提供該菌株的藥敏結果）」正常，不當錯誤；有藥敏卻無法唯一對應則警告，不能亂配。 |
| Imaging | 影像/核醫、心超、其他超音波等 HTML 或已支援 PDF；實際報告/日期，不是醫令完成與否的單純推論。 |
| Pathology | 病理報告；多日期保守核對。 |
| EKG / Endoscopy / Other | 既有支援 HTML/PDF 報告類型；Others 不代表所有未知格式能任意打開，未支援來源要告知。 |
| ER Consult | 最新一次急診醫囑有照會才前往急診系統，完整各照會欄位，見下節。 |

PDF 特例：
- PDF.js 本機解析，service worker/offscreen，沿用原本獲授權 iframe / 同來源正常 redirect 取得文件；巢狀 iframe、portal PDF 來源與身份日期處理經多次修正。
- >30 頁只讀前 5 頁，標示部分報告，需人工確認；不是完整報告、不可自動匯入。PDF 缺 MRN 或日期不直接丟棄，但仍需於已核對的患者頁/事件上下文、可取得的 ID/日期等確認；明確異病人停止。未知日期、受限、解析失敗、部分頁不要默認成功。
- PDF.js 無 vendor 時提示安裝/保留；ZIP 不包括 vendor。不得上傳 PDF 到第三方、繞開 PDF 文件權限、抓取其他療程或虛構內容。

## 5. 最新一次急診照會（已實作）

1. 掃描最新一次急診的醫囑內容，只有照會醫囑才導航，ER OFF 略過。不為每次歷史 ER 查詢。
2. 以病房/Portal/急診 hover 流程導航。核對 MRN、該 ER encounter（可取檢傷/來診等時間，優先同分鐘），日期相同但無時間只有唯一候選才可繼續；當日多次而不唯一必須停止，不把別人/別次會診匯入。
3. 支援就診/會診頁重用，確認點擊後更新及列表/目標筆數。讀出 8 欄：照會科部、照會時間、回覆時間、照會主旨、照會內容、病情描述、診斷、建議事項。支援多筆，每筆來源、時間保留；不把尚無回覆填造內容。只讀原本授權欄位，不點送出或編輯。
4. 完成後回病房作業（Portal 中轉），Workspace 顯示狀態；如返航未成或缺漏需人工核對。真正病人/權限疑慮停止匯入；獨立 ER 測試功能仍可 local preview，不匯入 Case。
5. Consultation Notes 獨立映射至 Admission。Stage 1/2 的照會日期時間、科別與處置以原始資料為準。

## 6. Workspace 資料傳遞、背景與匯入契約

### 標準流程

1. 建立 Case：從 Workspace 建立基本資料並儲存，**不自動擷取病歷**（歷史 Create Case auto 已廢棄）。
2. 已載入 Active Case，按「Retrieve Medical Records / 擷取病歷」。核對當前 Case ID/MRN、設定及已核准 Workspace 與 Portal 連線；從病房作業查 MRN，確認病房頁及 TimeLine。
3. 背景擷取：掃描、排除 OFF/range、依據逐筆讀取、ER 照會、分類/排序、錯誤資訊，Workspace 本機同步進度（約每 1.2 秒，不是 Railway 輪詢），統計 processed/total、讀取前排除、錯誤/警告、成功/略過欄位；保留完整可人工開啟 Preview。真正結果確認前不可顯示「匯入完成」。
4. **完整、核對通過、零錯誤/零警告**才自動儲存/匯入。其餘部分報告、時間未確認、讀取未結束、照會返航失敗等先 Preview，不能自動部分匯入（舊 v0.8.9 初次部分自動的行為已取代）。人工勾確認核對資料與核准環境後可儲存安全部分，但身分/權限問題必須停止，不能人工強制越過。
5. 初次匯入：原始 Admission 資料及相關 Stage 1/2 空白可填欄位；保留不同現有值，合規日期與 ER CC 在首次適用。後續重新擷取獨立 `portal_refresh`（最新 snapshot），v0.8.11/v9.7.17 起也補空白的 Stage 1/2，不覆蓋已編輯不同內容，也不改本次入院日期/CC、Weekly、Discharge。支援 Workspace 人工勾核對後，把**已儲存的同一 Case/時間**最新 snapshot 帶入空白 Admission，跨電腦可用；不能以這個按鈕繞過錯誤確認。
6. 承接 status ack：分辨「讀取完成」、「已儲存 snapshot」、「欄位帶入／略過」與「失敗」；歷史曾有 UI 成功而 Stage 1 空白，v0.8.11 對 snapshot 行為修正，最新仍需實機核對。
7. 只有按「開啟 Connector Preview」才開啟/重用；關閉 Preview 不取消背景工作；按「清除預覽並停止」才取消。結果暫存受信任的 extension `chrome.storage.session`（非長期磁碟），下次存取 >1 小時失效，擴充重啟、原 Workspace reload/close 或下一 job 清除；不是跨裝置 case 保存。病例切換與 job 範圍需驗證，不將舊 job 交新病人。

### 傳遞資料與限制

透過 `bridge.js`、`workspace.js`、`record-map.js`、`record-import.js`、status 腳本及 Workspace Gradio import callback；非直接 OpenAI 呼叫、非直接寫 DB。只向註冊核准來源、當前 tab/document/Session/Case 傳送或接受。 `his-v05-approval` 等既有核對 gate 及 Gradio 隱藏傳輸欄位不可繞過。

- 登記來源、MRN、case_id；payload 包含 `records`、`latest_admission_length`、`refresh`、`retrieval_settings`、`partial`、`retrieved_at`、`manual_initial` 等（依工作模式）；後端驗 schema/白名單、長度上限（500,000 chars）、Active Case、ID/MRN、日期時間、核對資料等。實際欄位 mapping 以 record-map 及後端白名單為準，變更時需兩端同步。
- Records 六個文字欄位鍵：`history_text`（Admission）、`outpatient_notes`（OPD）、`emergency_notes`（ER）、`labs`（按 LAB、Culture、Imaging、Pathology、PDF 分段的檢查文字）、`treatment_records`、`consult_notes`；另有首擷取相關 `admission_date` / `er_admission_chief`。latestAdmission 從唯一最近且含完成出院病摘的來源辨認。具體合併格式保持現行，不能破壞既有對應。
- 只匯入合法且相符病例，不覆蓋已有不同內容；若 job case 不同、登入失效、過大 payload、解析或權限錯誤，明確提示/停止。進階除錯保留舊 bridge 介面，不能當作安全 bypass。
- 背景擷取及 PDF 不呼叫 AI；傳輸到核准 Workspace 後可落伺服器病例 JSON。ER 主訴翻譯是 Workspace import 的特例 AI 呼叫，非 Connector 自行傳送。使用臨床資料的所有處理都需院方核准。

## 7. Discharge 自動填入（V0.8.6 起；修正於 .7/.8，實機待確認）

使用者工作流「病房作業 MRN → 最新住院『程』 → 目前清單最新 Progress / Weekly → source date + textarea」。僅 Active Case；最新住院核對 MRN 與 admission date。 
- 病房連結 suffix `LinkProgressNote`，示意 DOM id `NTUHWeb1_QueryInPatientPersonAccountControl1_DataGridAccountList_ctl02_LinkProgressNote`。索引會變，不應固定 ctl02 作患者身份。
- 頁面 `/WebApplication/InPatient/Ward/InsertProgressNoteContent.aspx`；識別新建或重用已更新頁面，不靠分頁在 Workspace 右方/左方/opener。舊頁不讀。
- 左側清單符合 Progress Note / Weekly 的最上方（排除其他 Note），例如 id `NTUHWeb1_ucProgressNoteList_grvSOList_ctrl1_NoteName`；選擇後確認內容更新與清單日期。若找不到、無權限、頁面未 reload、無合格 Progress 分別報錯。
- 年/月/日唯讀 inputs：`NTUHWeb1_BlankNoteMainTab_ucInsertDateTime_YearInput`、`..._MonthInput`、`..._DayInput`。讀 value 並驗日曆、月日與列表、住院期間；正文 `NTUHWeb1_BlankNoteMainTab_txbBlankContnt` 的 textarea.value 原文（非 innerText 壓縮）。不點任何認可/修改/新增病歷按鈕。
- 僅帶 Workspace `Discharge Date（YYYY/MM/DD）` 及 `Final week events & timeline`；日期是病程日**草稿**，不是出院事實。既有不同值不覆蓋，All weekly summaries 保留（空也可）、生成結果留原樣；不呼叫 AI/自動生成，保存沿用 Workspace。
- 實機曾停在最新 Note 列表（訊息「未找到已重新載入的『程』視窗」），修正以新 document/DOM freshness 與不靠開啟順序為方向；最終成功實機未在可取得紀錄中確認。下次提供去識別化頁面 DOM、path 不含 query，不需提供真實 MRN/姓名。

## 8. Progress 一期：診療醫令（V0.8.12，使用者已回報該階段讀取正確）

目的先找出病人做了/預計做的事，後續用醫令導向檢查結果，**兩大面板名稱不能等同只有抽血/影像**。未實作查報告與生成。

1. 目前已載入 Active Case，以病歷號查詢病房，核對最新住院及日期。點「診」title 診療醫令，id suffix `LinkTreatOrder`；例 `NTUHWeb1_QueryInPatientPersonAccountControl1_DataGridAccountList_ctl02_LinkTreatOrder`。新或重用頁如其他視窗，都要驗更新、住院及 MRN。
2. 選 `預計日` radio `NTUHWeb1_DisplayPatientOrdersUI1_rblSearchType_2`，value `PlanDate`。輸入 `..._txbStartDate`（YYYY/MM/DD，預設今天、Asia/Taipei）、`..._txbQueryDays`（預設/目前 1）；核對查詢日期不在住院前。之後 Weekly 多日功能待實作。
3. 按 `NTUHWeb1_DisplayPatientOrdersUI1_btnQuery`（查詢），等待 ASP.NET postback 更新與病人/查詢條件核對。
4. Read-only 擷取 `NTUHWeb1_DisplayPatientOrdersUI1_PatientLabOrders1_uPnlOrders` 與 `..._PatientRadOrders1_uPnlOrders` 的現有 table。現 UI 標示「檢查醫令原始區 I/II」，不是固定臨床分類；可能有 EKG/其他檢查。
5. 保留可見 name、order type、specimen、request sheet no、status、stage、預計日期時間及其他相關原始欄位/特殊註記，遇範圍外或陌生面板提示供核對，不把未知當 0 筆。不能點 edit/delete/check delete，不能藉醫令宣稱檢查已完成、有結果或已給藥。
6. 本地 Preview 顯示 raw 結果，切換 Case/日期使舊結果失效；不呼叫 AI、不寫入 Portal、不儲存病例。尚需配對未報告的之前醫令與實際各類報告；待使用者提供報告去識別化 HTML。

## 9. Progress 二期：生命徵象、I/O、處方及 MAR（V0.8.13 最新）

1. 病房作業查目前 case MRN、最新住院「生」（id suffix `LinkVitalSign`，不固定 ctl 編號）；定位生命徵象頁，核對 header `NTUHWeb1_PatientAbstractBasicInfo1_lblChartNo`、住院日期相關 `PatientInDateLabel` 等及文件更新。
2. `NTUHWeb1_btnShowPrescription`「顯示處方」在未顯示時才點。I/O `ckbIO` 勾選；藥物種類及給藥註記逐一勾選 `NTUHWeb1_TPRDrugSvgBox_ckbAntibiotics`、`..._ckbAnodyne`、`..._ckbHematological`、`..._ckbOthers`、`..._ckbMAR`（Lab 不算藥物）。每個 ASP.NET postback 等新資料、核對勾選，若後續更新重置 I/O 再套用，不能盲目 toggle。
3. 實際資料可能由 TPRScaleWrapper/embedded documents（SvgSignChart、SvgDatePrompt、SvgCode、svgIOSummery 等）組成；讀 chart 中 TableCode 的 `li[id][mytime][myvalue]`、`myvalueform`、`mynote`，保留 timestamp/value/note、None 等 sentinel，不猜缺值。可見類型包括 GCS、BP、TPR、SpO2、pain、身高體重、排便、肌力及其他；只按相同 ID 去重同一渲染標記，不刪不同 time 的紀錄。
4. 讀 `NTUHWeb1_TPRDrugSvgBox_svgContainer` 的 SVG text、line、path 等，解析 `showTip` 內的安全文字（不 eval JS），區分處方、產品名稱/劑量、MAR 原始標記與暫停；日期軸 MM/DD 及 x 座標是圖表相對位置，不可由此假造精確療程開始停止。處方不是實際 administration，MAR 保留時間與給藥註記。
5. I/O 讀可辨識的 visible table/SVG 標籤；附件構造與真實勾選後 table 未完全核對，若 raw SVG/text 或格式不明警告，避免假裝 I/O 為 0。還未有可靠的臨床 I/O 彙總、氧氣裝置/營養/管路/inotrope 自動生成。
6. 展示原始生命徵象、評估、處方與 MAR；不用 AI、不寫 Case/Portal、不做治療判斷。原先附件衍生 mock 測試曾得到 164 筆生命徵象/評估、29 處方標記、160 MAR、7 日標籤；僅測試 parser 能讀形態，不代表資料臨床正確或所有頁面皆可讀（不附原始附件/患者資料）。
7. **待實機**：I/O 勾選後真實表格、SVG 嵌入頁、postback freshness、日期軸、處方類別、MAR 暫停/處置、不同日期/病人重用及使用者焦點。資料來源取得後再規劃 report retrieval 與 Progress clinical output。

## 10. 測試、已知限制與版本演進

- 目前 ZIP 內已有多個 Node 流程模擬與 DOM Python 測試，例如 `test_vitals0813.js`、`test_retrieval080.js`、`test_reuse_consult072.js`、`test_workspace_status082.js`、`test_tabs.js`、`test_workflow.js`、PDF/RT/treatment tests 等。應先閱讀既有 tests/README，mock 不等於實機。不要把真實 HTML 當 fixture 或提交。
- 使用者已確認過 V0.3–V0.7.17 的多次實機迭代及 V0.8.12 醫令；最新 V0.8.13 尚缺完整實機驗證。之前開發紀錄稱通過 JavaScript 模擬 36 suites 及 Python 靜態/局部 mock；這不是本次交接重新跑過的結果。
- 交接已確認 ZIP 結構可解壓、讀取原始碼；未提供已裝 vendor、實際瀏覽器、正式登入、實時醫院 DOM 或真實資料，故不宣稱完整端到端已 pass。
- P0：現 Workspace 帳密與 Session 安全缺陷、外部資料合規；任何真實資料測試須獲院方核准。詳細 ROADMAP。歷史變更詳 CHANGELOG。
