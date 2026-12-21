# CHANGELOG.md — Clinical AI 專案版本歷史

本機基準整理沿用 v9.7.19 / V0.8.13，六份文件置於根目錄，擴充功能置於 connector/。已確認 Windows 與 Git 的 Workspace 雜湊差異僅為換行。未改程式或部署。

基準日期：2026-12-21（Asia/Taipei）。本文件是重建的交接版 CHANGELOG，不是 Git commit 清單。根據本對話、部分歷史開發紀錄、目前 Workspace 原始碼及 Connector README。未能完整取得所有早期 conversations、測試日志、Git 歷史與部署記錄；未確認精確版號的變更以版本範圍記載，不自行補造時間、作者或 release commit。

狀態：**已實作**指來源/程式存在；**待確認**指缺實機或精確歷史；**尚未實作**指新需求仍未完成；**已取代**指舊行為被後續決定取消。

## 1. 最新版本與近期發行序列

| Workspace | Connector | 主要變更與狀態 |
|---|---|---|
| **v9.7.19** | **V0.8.13** | 2026-12-21 基準。生命徵象 prototype 及處方、I/O、藥物類別、MAR；檢查醫令 I/II 不限定抽血/影像。PE 無法歸類放最前、Genitalia 不放無關 PE，Objective PE 明確全正常則 Grossly normal，局部操作錯誤保留畫面，Case 超過 14 天無開啟/顯著更新清理。皆已在程式實作，I/O、實機、留存行為及 Gradio 全流程待確認。 |
| v9.7.18 | V0.8.12 | Progress 原型：查最新住院「診」以預計日單天讀兩醫令面板，獨立 local preview，不入 Case、不生成。使用者回報此階段擷取正確；修診斷 Active 判斷（慢性疾病若為入院目的應 Active）、ICU transfer heading/Nil 排除。 |
| v9.7.17 | V0.8.11 | 修正「重新擷取顯示成功但 Stage 1 空白」根因：既有 refresh 只存獨立快照。刷新後補 Stage 1/2 空白欄位；可核對後手動將已儲存最新擷取資料帶入 Admission，不必重擷取；不同內容不覆蓋、既有 admission date/CC/Weekly/Discharge 不更動。最新端到端仍待確認。 |
| v9.7.16 | V0.8.10 | 根據實機回報再次修正第一筆住院無已完成出院摘要誤警告：通過新 iframe/MRN 的無完成出院正常略過，第一筆特定 pending 日期支線也不列錯。恢復零錯誤零警告才自動匯入。首次填 Admission，後續獨立存資料（下一版補空欄）。 |
| v9.7.15 | V0.8.9 | 本次住院略過缺出院摘要、Stage 1 帶資料、PE 星號改前方。該版本曾允許初次有安全部分自動匯入，**已由 .10 取代**，有錯不自動匯入。實機使用者仍見第一筆 error，促成 .10。 |
| v9.7.14 | V0.8.8 | 背景開頁時新增/重用 tab 在 Workspace 右側，不能依賴位置、前景或 opener。確認新文件/DOM 更新、正確頁面、身分；foreground guard 回復合理使用者頁。初次 PE 修改標 *** 在尾端，**後續 .15 改成前方**。 |
| v9.7.13 | V0.8.7 | Create Case 僅建基本資料，改手動「擷取病歷」；Discharge 病程頁新建/重用與 freshness 錯誤細化，解決停在列表後找不到新「程」的方向。實機待確認。 |
| v9.7.12 | V0.8.6 | Discharge 最新 Progress/Weekly 自動帶入初版：從「程」讀年/月/日與 textarea → Discharge Date 草稿 + Final week events，保留已有內容與 All weekly summaries；不 AI、不寫 Portal。 |
| v9.7.11 | V0.8.5 | 初修當次尚未出院誤警告；實際 Connector version 顯示、僅手動開 Preview；Settings 預設收合、浮動 Save 周邊需求於這段版本迭代完成（個別改動精確 commit 待確認）。此修正實機仍有殘餘錯誤，後續 .9/.10。 |
| v9.7.10 | V0.8.4 | 擷取由 service worker/offscreen 跑，不自動開 Preview，session cache；完整核對後背景匯入；使用者可換其他頁，Portal 原生搶焦點待實機。Workspace Stage 1/2 同步、自動儲存等此段版本迭代。當時 Create Case 自動擷取已被 .7 取代。 |
| v9.7.3–v9.7.9（含 .3.1） | 沿用較早 V0.8.x；精確配對待確認 | 12 類 Settings slider 左小右大、對齊刻度/顏色/收合；Diagnosis 智能分類與去碼、最新 discharge + OPD 補充、重要藥物及 status post；Stage 2 收合、Final Admission JSON/template、ROS/PE/NE、allergy/meds、CXR、Plan 及 Lab 格式；演進至自動 Stage 1→2。部分更新可取得檔名，但逐版精確責任不能完整復原。 |
| v9.7.2 | V0.8.3；另有 V0.8.2 開發包 | Workspace 整合 Connector 進度條、統計/未擷取/錯誤明細、按需 Preview/進階除錯，約 1.2 秒本機同步；預設模型 GPT-6.2 Sol（環境變數優先）。.2 與 .3 的精確差異缺完整紀錄。 |
| v9.7.1 | V0.8.1 | 重新擷取按鈕 → 依個人 Settings 重查 Portal，當時單存 `portal_refresh`；未改 Range 算法，未自動 Weekly/Discharge。 |
| **v9.7.0** | **V0.8.0** | 12 類獨立帳號 Settings（OFF–4Y），顯示底線 1Y、2Y/4Y擴大、逐類篩選；Culture 藥敏同檢體/菌株配對；無藥敏不是錯誤。此輪後改 slider；已存在個人化流程。 |

> 上表精確 V0.8.4–V0.8.13 / Workspace 配對由最新版 Connector README 可核對。Workspace 9.7.3–9.7.9 的多個實際檔案可取得，但完整逐版說明和 commit 不在可得資料中；不要推定每個細節的首發版號。上述版號不代表實際 Railway 已部署。

## 2. V0.7 / Workspace v9.6 系列（已完成的主要功能）

| Connector | 重要變更 |
|---|---|
| V0.7 | 手術與治療 PDF 本機 Preview 測試版，擴展手術/導管/化療/放療等資料。 |
| V0.7.0.1 | 手術開始時間優先；化療 tooltip 日期修正。 |
| V0.7.1（Workspace v9.6.5） | Surgical / Treatment Records 獨立欄位、mapping 與 Workspace 整合。 |
| V0.7.2 | 重用分頁與最新 ER 照會醫囑初篩。 |
| V0.7.3 | 獲授權正常查閱時姓名標記相容性。 |
| V0.7.4 | 最新 ER 照會測試版。 |
| V0.7.5 | 急診首頁快捷入口修正；後來不依賴快捷鍵。 |
| V0.7.6 | 急診照會獨立測試（不匯入）；當時暫停自動照會支線，後續正式整合恢復。 |
| V0.7.7 | 三頁面獨立照會測試，病房→Portal 正常導航、不複製。 |
| V0.7.8 | 急診病人查詢與就診選取。 |
| V0.7.9 | 照會核心三欄資料。 |
| V0.7.10 | 照會科部與時間。 |
| V0.7.11 | 照會主旨、內容。 |
| V0.7.12 | Portal 三層選單。 |
| V0.7.13 | 改 hover menu，不依紅色快捷鍵。 |
| V0.7.14 | 正式 ER 照會整合測試、獨立 Consultation Notes。 |
| V0.7.15 | 病房/Portal/急診主頁雙向導航。 |
| V0.7.16 | RT HTML 摘要 + PDF 既有支援；只讀當前療程；會診視窗點擊後重用並核對。 |
| V0.7.17（Workspace v9.6.6） | 使用者列為 V0.8 前的穩定基準，已歷經多次實機確認及修正；.17 相較 .16 的精確 diff/測試紀錄未完整取得，不猜測。 |

Workspace v9.6.x 亦已包含多帳號後台、Case 儲存載入、Admission Stage 1/2、Weekly、Discharge、OP Briefing、Enter 登入、回頂按鈕、Session 至少一小時、優先上次出院診斷/否則門診（已由 v9.7.x 智能判斷擴充）、Stage 1→2 手動 Copy。各 UI/後台首發到個別 patch 號未完全取得。

## 3. V0.2–V0.6 系列

| 版號 | 里程碑 |
|---|---|
| V0.2 | 既有開發背景指向 timeline 排序、Diagnosis 欄位；精確 Workspace 配對待確認。 |
| V0.3 | Weekly 與後台能力發展；完整逐版功能缺漏。 |
| V0.3.3 | Portal / HIS import 發展，README_v0.3.3 仍在擴充包。 |
| V0.4 系列 | 住院近 6M、門急診近 1Y，日期排序、出院 diagnosis / LAB、影像等，早期 ER 修正；V0.4.2 background preview、OPD/ER MRN 缺失與明確不符的測試；V0.4.4 workspace v9.6.1 本機 Preview 測試。個別更早 patch 差異待確認。 |
| V0.5.0（v9.6.3） | Workspace 手動核對匯入，原始 Preview 與身份檢查。 |
| V0.5.1（v9.6.4） | Portal 名稱統一。 |
| V0.5.2 | 簡化為一次確認匯入。 |
| V0.6.0 | HTML 檢查（LAB/Imaging/Pathology 等）。 |
| V0.6.1 | 門急住收合、檢查結果匯入。 |
| V0.6.2 | PDF.js 自動本機讀取，ZIP 不含 vendor，需保留/一次安裝。 |
| V0.6.3 | 巢狀 iframe PDF 來源辨識。 |
| V0.6.4 | PDF 存取診斷。 |
| V0.6.5 | 同來源正常重新導向相容性。 |
| V0.6.6 | PDF 欄位容錯及解析限制診斷。 |
| V0.6.7 | PDF tooltip 日期、>30 頁讀前 5 頁標部分。 |
| V0.6.8 | 日期預篩效能，保守處理多日事件。 |

## 4. 重大問題及現在是否解決

| 問題 | 現行措施 | 狀態 |
|---|---|---|
| Timeline 多科別門診時序不正確 | 依 tooltip/實際日期排序；各類原始區分；last discharge diagnosis 單獨取 | 已實作主要排序；record-map Admission 有最新先排特例，與全 Timeline 早→晚需求需核對，見 ROADMAP。 |
| PDF iframe、日期/MRN 缺、權限/長文件 | 同來源、嵌套、上下文核對；缺日期 warning、顯式 MRN 不符停止；長報告部分 | 多版本實作、實際來源/權限需確認。 |
| Culture 藥敏錯配 | 同檢體+菌株 # 編號，缺藥敏顯示沒藥敏；不猜對應 | 已實作。 |
| Portal hover 快捷鍵，急診照會重用與返航 | 主頁中轉原生 menu、最新 ER medical order 觸發、唯一 encounter、八欄、返病房 | 已實作，實機不同用戶待持續核對。 |
| Connector 每次跳預覽/搶前景，視窗在 Workspace 右側讀不到 | service worker、offscreen、manually open Preview、新/重用 document freshness、foreground guard | 已實作；Edge 原生行為和多 tab 實機待確認。 |
| 當次住院本來無出院病摘誤列 error | .10 第一筆特定條件正常略過，保留其他歷史錯誤 | 已實作；過往 .5/.9 實機失敗，最新版回歸必要。 |
| 進度 100% 已匯入但 Stage 1 空 | 區分首次/refresh，.11 snapshot 儲存後補欄與人工按鈕 | 已實作；不把修正當成使用者已實機確認。 |
| Stage 1 Generate 後仍需手動 Copy | 自動同步空欄/已同步值，保留手動 | 已實作，切換 case/手改回歸。 |
| Diagnosis ICD 碼、全 underlying、Nil/ICU heading | 去碼、候選整併、依入院目的分類、排除非診斷、尊重手動 | 已實作，clinical correctness 持續檢核。 |
| Final Admission 格式、無報告的 CXR、PE wrong slot | JSON renderer、原樣模板、禁無證據 narrative、PE prefix ***、other、明確 Grossly normal | 已實作，prompt 矛盾與實機輸出待確認。 |
| Discharge「程」找不到 reload/停在清單 | path + 新 document 或 DOM 更新核對、最新 note 選取；日期及全文 | 已實作，最新成功實機未完整取得。 |
| 3 分鐘 auto save、浮動 Save、全頁 Error | 3 min idle dirty、revision 檢查、局部 soft callback | 有實作，不代表所有 callback 皆免全頁錯誤。 |
| Railway 長期 memory 成本 | 14 天 case 清理已實作 | 不一定降常駐 RAM，需實測；備份/恢復及留存需審查。 |
| 明文密碼、內部 token、硬編碼管理回退 | 本交接由 v9.7.19 靜態檢視發現 | **尚未修正，P0**；不暴露實際憑證。 |

## 5. 測試證據界線

- **使用者實機回報**：V0.3–V0.7.17 多輪臨床擷取修正；V0.8.x 發現當次住院 error、擷取後未直接帶入、Discharge 停在清單與背景視窗位置問題；後來 V0.8.12 診療醫令擷取被回報正確。不是所有後續修正都取得實機成功回報。
- 既有開發紀錄：V0.8.13 先前以 mock/附件衍生測試生命徵象、處方與 MAR，I/O 待確認；多個 JS 模擬 suites（記錄為 36）和 Python 靜態/局部測試。不能聲稱這是本次交接新跑的端到端結果。
- 本次交接核對最新 Python、ZIP、manifest、README、source modules、prompt/template，計算 SHA-256、ZIP integrity；不修改程式、未登入 Portal/Railway、未調 AI、不執行真實臨床自動化，也沒有部署。
- 缺漏：早期對話完整內容、實際 Git log、舊版精確逐檔差異、全部測試輸出與正式環境部署/依賴/設定、所有臨床實機頁面、院方核准資訊。以上保留為待確認，不推測。

## 6. 目前明確已廢棄/被取代的做法

- Create Case 建立即擷取；現在手動擷取。
- 強制開 Preview/強制切頁；現在背景、按需 Preview。
- 有缺漏仍自動部分匯入；現在零錯零警告才自動。
- 重新擷取只能存 snapshot 無法補 Admission；現在補空白或核對後人工帶入。
- 依紅色快捷鍵、tab 位置/opener、每次手動關掉 TimeLine/會診頁；用 hover 與驗證重用。
- Diagnosis 單純複製全部門診（無出院時）；智能補充/分類、保留重要症狀與已確診疾病。原始病歷不去重。
- PE *** 在尾端；現在前方。完全正常且確實有本次 PE 的 Plan 刪 PE → 現在 Grossly normal。無關 PE 塞 Genitalia → 現在 other 首部。
- 舊長 STAGE2_PROMPT 直接生成 final note；現行以 JSON prompt + renderer。
- 預設模型 6.3 Astra 方案因成本不採用，目前程式預設 6.2 Sol；實際 provider/config 須驗證。
- Progress 原始兩個醫令區名限制成抽血、影像；現在標 I/II，先保留各類醫令結果。
