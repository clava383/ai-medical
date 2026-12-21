V0.8.13 / Workspace v9.7.19 更新
- Progress 檢查醫令原始區 I/II，不將其限定為抽血或影像。
- 生命徵象初版：原病人最新住院「生」，顯示處方、I/O、依序勾選藥物種類與 MAR；核對身分及每次更新。
- 本機顯示目前圖表的原始生命徵象及評估、處方及 MAR 標記（保留暫停、劑量和時間），不將處方當成給藥事實。I/O 表格格式尚需核對實機；無法辨識則顯示警告。
- 不寫入 Portal、不呼叫 AI、不儲存預覽於 Case。保留 vendor/pdfjs。
 
V0.8.12 / Workspace v9.7.18 更新
- Progress Note 初版：依已載入 Active Case，查詢病房作業最上方住院「診」；以預計日、1 天查詢抽血／影像醫令。
- 独立本機預覽；保留醫令名稱、類別、檢體、檢查單號、狀態、階段和預計日等可讀欄位。範圍外／未辨識項目顯示警告。非檢查結果，不呼叫 AI、不寫入 Case 或 Portal。
- 不依賴分頁位置或 opener；新文件或確認更新、病人及住院日期相符才讀取。若醫令頁表頭不同，需提供去識別化表頭 HTML。
- 保留 vendor/pdfjs（本 ZIP 不包含 PDF.js vendor）。

V0.8.11 / Workspace v9.7.17 更新
- 根因：重新擷取（既有已擷取 Case）舊版只寫 portal_refresh，不填 Admission。新版在儲存獨立快照後，分別補入 Stage 1 / Stage 2 空白欄位，不覆蓋原有不同內容；不更動後續重新擷取的本次入院日期／Chief Complaint，也不更動 Weekly、Discharge。
- Workspace 提供勾選確認後將已儲存最新擷取資料帶入 Admission 的按鈕。同一 Case、同一時間的快照必須核對；換電腦／重啟後既有伺服器快照仍可用，不需重新擷取。先核對錯誤的 Preview，不能繞過安全檢查。
- 有錯誤／警告時不自動匯入；首次擷取流程、當次住院無已完成出院摘要的正常略過及 PE 標記保持。保留 vendor/pdfjs。

V0.8.10 / Workspace v9.7.16 更新
- 第一筆 Admission 的 timeline_no_completed_discharge（已核對 MRN 與新 iframe 後回傳的無已完成出院病摘）直接正常略過；另一條 pending admission 日期未確認路徑亦不將第一筆列入錯誤。只有經原先日期核對的結果才填寫入院日期；其他住院缺漏、病歷號、日期衝突、權限與讀取錯誤維持警告／停止。
- 恢復零錯誤／零警告才自動匯入。部分報告、日期未確認、讀取未結束、照會返航失敗均須 Preview 人工確認。首次完整擷取填 Admission；後續完整擷取獨立保存，不覆蓋現有資料。
- 同時更新 Workspace 及 Connector，保留 vendor/pdfjs；PE 前置標記及其他功能維持。

V0.8.9 / Workspace v9.7.15 更新
- 第一筆住院（使用者流程中的本次住院）：通過新 iframe、MRN 與可取得日期核對，未有已完成出院病摘時列正常略過；過往住院缺漏和身分／權限錯誤仍保留。無可確認日期不填日期。
- 首次手動擷取掃描正常結束後，自動匯入已成功擷取的資料，即使部分檢查或歷史紀錄缺漏；Workspace 保留警告與部分擷取狀態，不覆蓋不同的既有資料。中途停止、病人／權限疑慮仍阻擋安全自動匯入；後續重新擷取維持獨立保存流程。
- Final Admission PE 修改處改在前方加 ***。更新兩個版本，保留 vendor/pdfjs。

V0.8.8 / Workspace v9.7.14 更新
- 時間軸、急診照會、病程及 Portal 主頁不依賴分頁位置、是否在前景或 opener。仍核對核准來源、實際文件更新、頁面型態及既有病人／就診核對條件；舊頁未更新或多個候選視窗不讀取。
- 背景擷取不移動分頁；若 Portal 原生視窗搶前景，只在該視窗仍在前景時回復最近的非 Portal 使用者分頁。Edge 原生視窗及分頁休眠仍須實機確認。
- Admission PE：僅實際修改的模板片段尾端加入 ***；未變更的模板、病史、治療計畫不加標記。
- 更新兩個版本，保留 vendor/pdfjs。

V0.8.7 / Workspace v9.7.13 更新
- 建立 Case 僅建立基本資料，不自動擷取。由 Workspace「Retrieve Medical Records / 擷取病歷」手動觸發。首次擷取核對後匯入 Admission Stage 1/2（保留既有不同內容），後續擷取獨立保存；其餘流程不變。
- Discharge 病程視窗：接受 Edge 保留其他 opener 的新／重用視窗；嚴格核對來源、實際文件更新或病程清單 DOM 更新、病歷號、入院日期及最新病程日期。區分找不到視窗、未重新載入、無權限、表頭問題等錯誤，不讀未更新的舊頁面。
- 請更新兩個版本並重新整理 Workspace；保留 vendor/pdfjs。

V0.8.6 / Workspace v9.7.12 更新
- Discharge Note 新增「Import latest Progress Note / 自動帶入」。僅處理目前 Active Case：病房作業查詢病歷號、核對最新入院日期、點擊最上方「程」，接受唯一新視窗或原視窗重新載入；核對病程頁病歷號與入院日期。
- 讀取左側最上方符合 Progress Note / Weekly 的病程，核對清單月日與唯讀年、月、日，取 textarea.value 原文，僅帶入 Discharge Date 及 Final week events & timeline。病程日期只是出院日期草稿而非實際出院證明，請核對。
- 不覆蓋不同的既有欄位，不改 All weekly summaries、生成結果或 Portal 任何資料；不呼叫 AI API、不自動生成、不自動開啟 Connector Preview。沿用 Workspace 自動儲存及手動儲存。
- 初版以使用者提供的 Portal HTML 與 InsertProgressNoteContent.aspx 路徑實作，未實機核對。若頁面路徑／表頭／日期欄格式不同，安全停止並顯示原因。請勿提供含 SESSION 的網址。
- 更新保留 vendor/pdfjs。

V0.8.5 / Workspace v9.7.11 更新
- 本次未出院住院：核對新報告病歷號、住院日期/唯一時間軸提示、病房作業日期及歷史住院順序；確認為本次後正常略過，不列入未擷取或錯誤。未確認的舊住院缺漏、病歷號不符、受限或日期衝突仍保留警告／停止。
- 正常擷取及自動匯入均維持 V0.8.4 背景流程；只有使用者點擊 Workspace 的 Preview 按鈕才開啟 Connector Preview。Workspace 顯示實際 Connector 版本，舊版請停用後重新載入。
- Edge 擴充功能若仍顯示 V0.8.2，請確認 edge://extensions 中僅啟用一份 Connector，更新原資料夾並重新載入，保留 vendor/pdfjs。重新整理 Workspace 和 Portal。
- Portal 原生時間軸／照會視窗及 Edge 分頁休眠仍須實機測試。

V0.8.4 / Workspace v9.7.10 更新
- 正常擷取由 service worker 與隱藏 PDF.js 解析文件完成，不自動開啟 Connector Preview，不切換至病房、時間軸、急診或 Workspace 前景。
- 點擊 Workspace 的「開啟 Connector Preview」才開啟或重用預覽。關閉 Preview 不會取消擷取；「清除預覽並停止」才取消。完成結果僅暫存在瀏覽器 extension session 記憶體（非磁碟、僅受信任擴充功能頁面），供 service worker 休眠後手動開啟；重新啟動擴充功能、關閉或重新載入原 Workspace 分頁、開始下一個擷取會清除。超過一小時後下次存取失效。
- 完整、核對通過的 Create Case 與 Refresh（須搭配新版 Workspace）會背景儲存；Refresh 只更新 portal_refresh，不覆蓋已編輯資料。有錯誤、部分 PDF 或日期未確認仍須人工核對。
- 新增 offscreen 權限供本機 PDF.js worker；沒有新增網站存取範圍。更新時保留 vendor/pdfjs。
- Portal 原生時間軸／照會可能仍開啟或重用原生視窗；其自行搶前景及 Edge 休眠行為需要實機驗證。擷取時可切換其他分頁，但不要操作正在讀取的 Portal 或切換目標 Case。
- 獨立急診測試維持其原有前景測試流程。

V0.8.3 / Workspace v9.7.2 更新
- Workspace 原 JSON bridge 區域改為本機進度、擷取統計、未擷取／錯誤清單；透過已登記的 Connector 每 1.2 秒同步同一分頁／文件／Case 的診斷資料，無伺服器輪詢或 AI 呼叫。
- 保留完整 Connector Preview、PDF.js、人工核對及既有匯入 callback。進階除錯可顯示原傳輸表單；確認未送出時才可手動 Apply。
- 進度為本次本機 Preview 的即時狀態，關閉 Preview、重整 Workspace、重啟擴充功能或切換 Case 不保留跨文件狀態。預設 API 改 GPT-6.2 Sol；Railway OPENAI_MODEL 仍優先。
- 更新須保留 vendor/pdfjs；不更動擷取範圍／日期演算法或 Weekly／Discharge 自動填入。

V0.8.1 / Workspace v9.7.1 更新
- 目前 Active Case 的 Refresh Medical Records 會重新查詢 Portal、依已儲存的 Settings 擷取，並開啟新的 Preview。
- 核對確認後只將最近一次重新擷取獨立保存於 Case.portal_refresh；不變更既有 Admission、Weekly、Discharge 資料。此版本尚未自動帶入 Weekly 或 Discharge。
- 保留原 Create Case 匯入流程及 PDF.js（更新時保留 vendor/pdfjs）。
- 本版沒有變更時間軸顯示範圍／擷取日期演算法。

【V0.8.0 Culture 菌株藥敏對應】
- 以同一檢體表格及明確菌株標籤（含 # 編號）對應藥敏；支援直接位於表頭的編號標籤。缺少該菌株藥敏時標記「沒藥敏（此報告未提供該菌株的藥敏結果）」，不因缺項報錯。
- 實際藥敏無法唯一對應、表格不完整時保留人工核對警告，不猜測菌株或 S/I/R。其他擷取及匯入流程不變。

【V0.7.16 放療 HTML 摘要與會診視窗重用】
放療事件一次點擊後辨識 HTML 摘要或 PDF；HTML 只讀目前選取療程，核對病歷號及日期，不讀下拉選單舊療程。
會診視窗可重用本次主分頁關聯或本擴充功能已確認的舊視窗，須在點擊後重新載入且通過原有照會清單核對。舊文件不讀取。
原匯入欄位及網站權限不變。

【V0.7.15 主頁雙向導航】
以病房作業、Portal 首頁、急診醫療三個已知頁面為主路徑。整合照會先切回原主分頁，若病房已重新載入則重新核對 MRN。透過正常選單及連結導航，僅接受同一主分頁或本次開啟的相關新視窗，不使用時間軸／會診視窗作主頁，不複製分頁、不重建 SESSION 網址。照會成功後若原病房仍在則保留，否則透過急診 Portal 連結及診間病房選單返回；返回失敗不丟棄照會。下次匯入若找不到病房作業且僅有一個已知首頁或急診主頁，可嘗試返回病房，若有歧義停止。保留 MRN／檢傷時間核對及匯入確認。獨立測試仍保留急診及會診視窗，不自動返回。其他 PDF 功能不變。真實 Portal 路徑仍須驗證，特別是病房入口是否最終載入 OpenWard.aspx。

【V0.7.14 急診照會正式整合測試】
- 時間軸讀完後僅檢查最新一次急診醫囑，有照會才走 V0.7.13 三層選單與獨立測試共用流程；不複製分頁、不另開時間軸、不重建 SESSION URL。
- 以時間軸同次急診的檢傷時間（分鐘精度）核對急診頁面；缺檢傷且當日只有一次急診時以日期核對，同日多筆無檢傷時間則停止。病歷號核對及限制查閱不變。
- 成功完整讀取的照會映射至既有 consult_notes，沿用一次人工核對後匯入 Stage 1/2 的流程；Workspace v9.6.6 已支援，不須部署。既有內容不覆蓋。
- 失敗照會不匯入；其他已核對病歷仍可預覽，明確病人／急診身分不符或限制查閱則停止整次匯入，請重新核對。保留獨立測試入口。
- 初次整合仍保留急診及會診分頁供核對，原生首頁若取代病房分頁，下一次使用前須手動返回病房作業。完成後切回 Preview。未改動其他擷取範圍及 PDF 限制。
- 需院方核准的資料處理環境，並已授權病房、Portal 首頁、急診三個網域。真實 Portal/Railway 端到端待實測。

【V0.7.13 急診照會獨立測試：hover 選單】
- 首頁選單支援一般點擊、JS 滑鼠進入事件及 CSS hover。一般可見連結優先；純 CSS 收合時，僅在標準巢狀 ul.dropdown-menu、明確 hover 樣式規則、唯一正確正常連結且未標示隱藏／停用時，以正常連結啟動導航。未改 CSS、未重組 SESSION、未新增網站權限。不使用紅色快捷鍵。
- 若無法確認結構，等待最多 20 秒，可將滑鼠移到醫療系統／急診系統選單供正常顯示；仍失敗則停止。請提供去識別化的選單 li／ul HTML（不可含 SESSION、病人資料）。
- 仍為本機獨立測試：不開時間軸、不複製分頁、不匯入 Workspace。其他擷取流程及病人核對不修改。真實 Portal 待驗證。

【V0.7.12 急診照會獨立測試：三層選單】
- 只修改獨立測試首頁導航：醫療系統 → 急診系統 → 急診醫療，不依賴紅色快捷鍵。
- 使用目前登入頁的可見選單及原生點擊，核對來源與路徑，不重建 SESSION，不修改權限。
- 已展開的選單不重複點擊；等待子選單可見，若結構不符或無法展開則停止並標明步驟。
- 保留 V0.7.11 八項照會擷取、最新急診身分核對及本機 Preview。不整合 TimeLine 或 Workspace。
- 從病房、首頁、急診頁均可啟動；保留 vendor/pdfjs，重新載入擴充功能。不需要更新網站。
- 此版本假設 Bootstrap 巢狀 li 選單，若實機使用純 CSS hover 或其他結構，需提供去識別化的完整選單 HTML。

【V0.7.11 急診照會主旨與內容】
- 每筆照會新增唯讀 INPUT TextboxMainPurpose（照會主旨）及 TEXTAREA TextboxDescription（照會內容），直接讀取 value；保留原有三個回覆欄位及科部、申請／回覆時間。缺少新欄位時保留其餘紀錄並標示未取得，空白與未取得不同。
- 五欄合計上限 100,000 字元；保留原有病人及報告核對、序號去重、回覆三欄不可全空的限制。不修改頁面導覽、權限、Workspace 匯入；仍為本機獨立測試。

【V0.7.10 急診照會科部與時間】
- 每筆從唯讀可見的 lblViewNOTResult 取得被照會科部（含括號專科）、照會申請時間，從 lblPreviousReply 取得回覆時間；缺少回覆時間時使用明確標示的最新回覆更新時間，並註記來源。無法辨識時標記未確認，不用急診時間或其他日期代替。
- 若可辨識照會序號，使用序號核對重複報告；無序號時保留原本三欄全文比對。序號僅供本機去重，畫面不顯示醫師姓名、識別碼或 IP。
- 保留獨立測試、不開時間軸、不自動匯入 Workspace；原本網站權限及病人核對不變。

【V0.7.9 急診照會三欄擷取】
- 沿用 V0.7.8 已實機確認的獨立流程。每筆照會分別擷取唯讀 textarea：TextboxReplyContent（病情描述）、TextboxDiagnosis（診斷）、TextboxSuggestion（建議事項），保留原始換行；原欄位空白明確標示。三欄合計上限 100,000 字元。
- 逐筆使用既有查詢按鈕；相同病情描述但診斷或建議不同不再被判為重複。三欄全文完全相同仍停止，以免錯讀舊報告；若有此情況需要去識別化的選取列 HTML 確認選取狀態。
- 不新增網站權限、不開時間軸、不複製分頁、不匯入 Workspace。其餘功能保留。真實 Portal 三欄與多筆照會待驗證。

【V0.7.8 急診病人查詢與選取修正】
- 只修改獨立照會測試。查詢可能更新同一份文件或完整重載；若同一份文件，需看到左側清單文字或元素實際變動，否則不點擊舊清單。
- 依使用者確認的原生清單最新優先順序點第一列姓名（清單可能只顯示 No、檢、姓名，查詢欄可能清空）。點開後從上方同一病人基本資料表核對病歷號與檢傷日期時間，核對成功才開會診；不擷取不符病人報告。
- 不新增權限、不開時間軸、不複製分頁、不匯入 Workspace。若清單沒有可確認更新或上方欄位不符則停止，並提供分階段錯誤。真實 Portal 結構仍待驗證。

【V0.7.7 三頁面獨立照會測試】
- 病房作業 ihisaw.ntuh.gov.tw /WebApplication/InPatient/Ward/OpenWard.aspx → Portal 首頁 portal.ntuh.gov.tw /General/NewRedirect.aspx → 急診醫療 ehisaw.ntuh.gov.tw。
- 首次需按新版「授權病房／Portal 首頁／急診（照會測試）」，新增實際 Portal 首頁網站權限；不更改原有網站登記，不寫入 SESSION。
- 只在病房作業點 PortalImg；首頁只點可見紅色急診醫療快捷按鈕；急診頁直接查詢。支援同分頁正常導航或有明確 opener 的新首頁，不複製分頁、不開時間軸、不關分頁。如果首頁無法核對關聯，可手動到首頁重新啟動。
- 保留 V0.7.6 的本機獨立測試及病人核對；不匯入 Workspace。正常病歷擷取及自動照會支線暫停狀態不變。Workspace 不需更新。
- 若病房作業原生首頁操作為同分頁導航，該分頁會依正常流程轉頁，不保證保留原病房畫面。測試請核對實際導覽；本版僅合成測試。

【V0.7.6 急診照會獨立測試版】
- 先手動到 Portal 首頁（有紅色「急診醫療」按鈕）或已登入的急診醫療頁。點 Connector 圖示，輸入 MRN，按「只擷取最新急診照會（獨立測試）」。不要從 Workspace Create Case 啟動照會測試。
- 使用目前分頁、不複製分頁、不點 PortalImg、不開啟或掃描 TimeLine。首頁以可見快捷按鈕正常導航；已在急診醫療則直接查詢。最新一列須核對 MRN、來診日期；同日多筆須能確認順序。僅讀取會診清單逐筆指定病情描述。
- 此獨立模式不先檢查醫囑，請使用核准且已知最新急診有照會的測試病例。結果僅在獨立本機預覽，不匯入 Workspace，不呼叫 AI。保留急診和會診分頁方便除錯；關閉或清除預覽停止後續步驟並清除結果。
- 本版暫停原本時間軸後自動照會支線，仍保留醫囑候選判斷和其他正常擷取／匯入功能。原先 Treatment PDF 來源錯誤不處理。保留 vendor/pdfjs；Workspace v9.6.6 不須更新。
- 模擬與 Chromium DOM 測試通過；真實急診表格日期格式、會診視窗關聯及是否為完整頁面更新仍須實測。若失敗請提供獨立預覽的步驟與錯誤碼，不要提供病人資料、SESSION 或完整 URL。

【V0.7.5 急診首頁快捷入口修正】
- 不再經過醫療系統及急診系統兩層選單；使用首頁可見的紅色「急診醫療」按鈕及瀏覽器原生導航，限制已確認來源與路徑，不保存或重組 SESSION。
- 支援原工作分頁更新或該分頁新開且 opener 可確認的首頁視窗；只清理已確認的工作分頁。若首頁未提供可核對的關聯，或入口不唯一，停止照會支線並提示。原 Portal 與 TimeLine 保留。
- 其他擷取及匯入方式不變；仍只查最新急診，照會僅本機預覽。Workspace 維持 v9.6.6。既有網站授權沿用。
- 本版僅合成資料測試，需實際 Portal 驗證。

【V0.7.4 最新急診照會測試版】
- 更新後在 Connector 首次設定／網站權限按「授權急診系統」，允許 ehisaw.ntuh.gov.tw。沒有授權或無照會醫囑時不會查詢。
- 原 ER 擷取維持近一年；僅最新一次 ER 的 Physician orders 觸發會診查詢。同日多筆使用來診（次選檢傷）時間，無法唯一確認或 ER 讀取不完整則停止此支線。
- 複製原查詢分頁，使用正常首頁、醫療系統、急診系統、急診醫療入口，輸入病歷號後核對最新一列病歷號與日期，開啟該次會診新視窗，逐筆按查詢，只讀指定 readonly textarea 的 value。
- 目前要求完整新文件 postback、查詢結果列中有可核對的病歷號和單一日期、會診視窗有明確 opener、會診清單保持一致。這些是待實機確認的保守條件，未提供完整清單 HTML，不猜測欄位。
- 照會內容只保留本機 Preview 記憶體，不加入匯入 payload。維持 Workspace v9.6.6。原有匯入仍遵循核准環境與確認程序。
- 只關閉可確認本工作建立的分頁；原 Portal、Timeline 不關閉。未辨識的新視窗可能保留供人工核對。
- 尚未經實際 Portal 驗證，若失敗請提供錯誤碼與去識別化的相關 HTML，不提供 SESSION。

Clinical AI Connector v0.4.4 — 本機預覽測試版（搭配 AI Workspace v9.6.1）

【安裝／更新】
1. 先備份目前已載入的 v0.4.3 擴充套件資料夾。
2. 將本 ZIP 解壓縮，把 clinical-ai-connector-v0.4.4 資料夾內所有檔案覆蓋到原本已載入的資料夾（不要在舊資料夾內再放一層新資料夾）。
3. edge://extensions/ 按原擴充功能的「重新載入」，停用其他重複版本；重新整理 Workspace 與 Portal 查詢頁。相同擴充套件 ID、瀏覽器設定檔及權限下，既有登記通常保留。
4. 若顯示未連線：popup → 重新連線 Workspace（保留設定）→ 重新整理。只有網站登記失效時才重新授權。無新增 manifest 權限。
5. 僅使用院方核准的 Portal、Workspace 與測試環境。瀏覽器授權不代表院方核准。

【V0.4.2 修正】
- 確認新時間軸分頁後立即啟用本機 Preview，接著在背景讀取，不等待 Preview 輪詢。
- 住院仍須核對 MRN；OPD/ER 沒有可辨識 MRN 時沿用已核對的時間軸文件身分。明確不同 MRN、受限或 iframe 更新不明仍停止。

【V0.4.1 修正（保留）】
- 同病人多列：使用已核對的最近入院日期選擇唯一入口，不以列號猜測。
- 僅時間軸入口在 MAIN world 執行，對已確認的 ASP.NET 連結呼叫原生 PostBack；其他擷取仍為 ISOLATED world。
- 分頁偵測 24 秒，區分無導覽、無控制項、表頭不符等失敗原因。
- 須驗證實際 Edge/Portal；本版僅在虛構資料測試，並非已確認修復正式 Portal。

【操作】
在 Workspace v9.6.1 輸入 MRN，Name/Age 留空，按原網站 Import from Portal。核對 MRN/Name/Age/Sex，人工按 Create Case。
在成功透過網站 Import from Portal 填表後，真實使用者點擊 Create Case 才會啟動新版流程；不攔截 Create Case 原事件、不替使用者自動建立病例。現階段僅確認按鈕點擊，未確認後端 Create Case 已成功回傳。
系統嘗試開啟已核對病人的 EMR 時間軸，點 1Y、啟用 Stack，掃描畫面 DOM 中的 Admission/OPD/ER 事件，逐筆點擊並等待 iframe 更新。請勿在掃描期間操作 Portal 或切換病人。確認時間軸開啟後即切換至獨立本機預覽分頁（chrome-extension 網址）。若有失敗，請看預覽中的錯誤紀錄，不要把部分結果當完整病歷。
不會寫入 Workspace 的 Stage 1/Stage 2 病歷欄位、不自動上傳、不呼叫 AI API。原 v0.3.3 基本資料填入網站仍維持原行為。病歷預覽只在擴充功能記憶體及預覽 DOM，沒有寫入 storage 或外部服務。請關閉預覽或按清除預覽；若擴充功能停止、重新載入或被瀏覽器清除記憶體，需重新操作。預覽可能因瀏覽器暫停而失效。
Popup 的舊備用查詢及虛構填表測試不會觸發 V0.4；請用 Workspace 的 Import from Portal。若時間軸在 Portal 原查詢分頁開啟，請在下一位病人查詢前手動返回原查詢頁。

【擷取範圍／決策】
- 1Y 掃描已渲染 DOM，不保證虛擬化隱藏的事件全部存在。依可確認的實際日期過濾近一年（瀏覽器本地日曆），不固定筆數。
- Admission：使用 DischargeNotePatBasic 入院日與出院日，且必須有可讀取病摘。在預覽保留近六個曆月內出院的所有已讀取完成住院（最新出院在前）；若同住院有多份可見病摘，保留全部，不猜測權威版本。若某候選失敗，結果只代表已成功讀取的住院。
- OPD/ER：已渲染的可確認日期紀錄，按日期由早到晚排列；相同日期與文字的不同事件亦保留。OPD/ER 讀取既有確認的表格 ID，保留基本資訊及欄位文字。醫師姓名若在可讀取欄位中會保留，不額外推測。
- 不從像素位置或時間軸索引猜日期；支援 YYYY/MM/DD、YYYY-MM-DD，嚴格驗證。日期不明或矛盾列為未擷取。
- 限已登記 Portal 同 origin 的時間軸及可讀 iframe。分頁須為原 Portal 分頁或本次操作後新開啟、同來源且符合已確認的 EMRTimeLine.aspx 路徑；若 openerTabId 有值則必須指向原 Portal。無 opener 時須核對可見病人表頭 MRN；所有候選均核對病人表頭，舊分頁不重用，不任意選擇其他分頁。若院方時間軸使用其他來源、特殊 popup 或 vis-timeline 合成 click 無效，先報錯，不放寬驗證。
- 住院必須從新載入的病歷基本資訊核對 MRN；OPD/ER 若沒有可辨識 MRN，沿用已核對的時間軸文件身分；明確不同 MRN、受限、iframe 無法確認更新時停止。無法讀取住院表頭的未完成住院也可能造成停止，待真實 Portal HTML 確認。實際事件 outerHTML、不同版本病摘規則及 OPD/ER 更細部篩選未完整找回；此版以已確認規格完成可測試實作。

【測試與限制】
V0.4.2 新增測試：以模擬 Chrome API 確認 Preview 啟用先於事件掃描／讀取且不依賴 Preview 輪詢；Chromium 虛構 DOM 測試確認 OPD 與 ER 缺少 MRN 仍讀取、明確不符停止、住院缺少 MRN 停止。
JavaScript node --check 通過；以 Chromium about:blank + srcdoc 虛構 DOM 測試通過（不連 Portal）：1Y/Stack、六筆事件分類、住院未完成排除、最近完成住院、保留兩份病摘版本、ER 重複 ID 醫囑、日期排序、病歷號不符停止、iframe 未更新停止、原病人查詢重複/衝突/限制/無結果、基本資料及 M/F 填表。
本環境正常 HTTP 導覽回傳 ERR_BLOCKED_BY_ADMINISTRATOR；無法完成 Edge 真實擴充功能、service worker、跨分頁、Gradio Create Case 或正式 Portal 端到端驗證。這是本機測試版，並非正式臨床部署版。請先用院方核准的測試／虛構病例驗證。
舊版詳細說明保留於 README_v0.3.3.txt；V0.4 與它衝突的部分以本文件為準。mock_his.html、mock_workspace.html、mock_timeline.html、mock_record.html 僅使用虛構資料。可在本機 HTTP 測試環境使用，不直接使用 file://。

【回報】
若失敗，請提供錯誤代碼或去識別化的預覽畫面，若日期無法確認提供對應事件的去識別化 outerHTML（包含 title/data-*），若 iframe 無法確認更新提供去識別化的新舊結構。不要提供病人姓名、MRN、出生日期、原始真實病歷或可識別截圖。原 Portal 日期 warning（Moment.js 非 ISO 日期格式）未修改 Portal 原生程式。

【V0.4.3 增量修正】
- 主動將 Portal 原查詢分頁設為前景後才送出 PostBack；時間軸核對成功後，先於前景完成 1Y/Stack/事件掃描，再切至 Preview，自動開始讀取。未放寬原本分頁及病人核對規則。真實背景節流、瀏覽器分頁及 service worker 仍需實機驗證。
- OPD/ER：若事件 data-start、title 或內容 title 提供唯一、明確的完整日期，且超出近一年，在開啟病歷前排除。無日期或日期不唯一者仍須開啟核對；住院區間結束日期未確認故保留原流程。預覽顯示讀取前排除及需開啟核對日期的筆數；不保證所有歷史事件均能預篩。日期篩選仍使用瀏覽器本地日曆。
- ER：MovementContentTable 歷史動向優先取來診日期，缺少則取檢傷日期；不採用離部日期。與基本資料或事件日期明確衝突時不猜測。保留原本 MRN、iframe 更新及權限保護。
- Preview 已失效時清除舊進度和錯誤紀錄。既有 Workspace、API 和權限不變。
- 模擬 Chrome API 分頁次序及 Chromium 虛構 DOM 測試通過（新增日期預篩、無日期 ER 保留、歷史動向日期解析）。真實 Portal 日期 metadata 尚未確認，無法承諾完全避免讀取舊病歷。

【V0.4.4 增量修正】
- 前景切換確認 active 及視窗 focus，失敗最多重試三次；預覽切換失敗時仍繼續擷取，結束後再嘗試切換。尚未驗證真實 Edge。
- 住院出院日期近六個曆月，OPD/ER 近一年（起訖日皆包含），使用瀏覽器本地日曆；保留所有符合範圍的住院及不同病摘版本。精確相同的住院紀錄去重。
- 分開顯示 DOM 原始事件、讀取前排除、待讀、已處理、讀後日期排除、保留紀錄。讀後超出日期不再視為錯誤。未確認完成病摘仍列未擷取，避免誤認為完整。
- 不宣稱 DOM 事件等於全部近一年病歷。沒有可靠日期 metadata 時仍需開啟核對。維持 MRN／來源／iframe 驗證、ER 來診日期及本機預覽；未新增權限。

============================================================
V0.5.0 — Workspace 手動核對匯入（需配對 v9.6.3）
============================================================
原有 V0.4.4 時間軸擷取、日期篩選、分頁切換、MRN 安全規則不變。
擷取結果仍為本機記憶體資料，不自動送出、不呼叫 AI API。

1. 將 main_app_v9_6_3.py 部署至既有 Workspace（改名 main_app.py）。
2. 病歷匯入預設停用。只有院方核准了目的站、資料儲存與處理流程，才可由
   管理者設定 HIS_RECORD_IMPORT_ENABLED=1 並重新部署。未核准請只用虛構資料測試。
3. 更新擴充功能並重新載入、重新整理 Workspace/Portal；保留原登記站址。
4. Import from Portal → 核對基本資料 → Create Case → 原有 Local Preview。
5. 擷取結束後檢視 V0.5 欄位對應及完整性，勾選確認，再按「準備匯入 Workspace」。
   擴充功能只把 JSON 填入原始 Workspace document 的匯入欄位，不會點 Apply 或呼叫 API。
   需原始建立 Case 的 receipt、相同 Case ID/MRN、active status 及已啟用標記；
   若重載、切換 Case 或找不到新建 receipt，拒絕匯入。Import Medical Records 可回到本次預覽。
6. 核對 Workspace 當前 Case 及 JSON 後，手動按 Apply imported records。
   此步才將病歷送至 Workspace 後端並儲存；原有 session/使用者/Case 權限驗證保留。
   匯入至 Stage 1/2 的 Known History、OPD、ER，不覆蓋 UI 或已存檔的不同內容。
   只對最新住院的單一明確出院病摘解析出院診斷；多版本或不明確則保留空白。
   不自動判定本次 Active/Underlying，不填入本次 PE、Additional History 或 Admission Date。
   不自動生成 Checklist、Timeline 或 Admission Note；沿用原有生成按鈕。
7. JSON 上限沿用 500,000 字元，超出拒絕而不截斷。若本次擷取部分失敗，需先人工核對。
   關閉 Preview 清除本機預覽，但已準備的 Workspace JSON 不會自動清除；若取消匯入，請清空欄位。
   成功 Apply 後 JSON 欄位清空。已切換 Case 的舊 JSON 無法通過後端核對。

本版驗證：原有 Chromium mock DOM、Node 分頁/日期/工作流程模擬、新增 Chromium
匯入 DOM 測試、Python 後端匯入函式的隔離測試與語法檢查。
未在真實 Portal、Edge 擴充功能跨分頁端到端及 Railway 部署環境測試。

V0.5.1 — Portal 名稱統一（搭配 Workspace v9.6.4）
僅更新畫面文字及版本。原有 HIS_RECORD_IMPORT_ENABLED、his-* 元件 ID、clinical-his-* 事件、網站設定、來源網址與擷取及匯入邏輯維持不變。


V0.5.2 — 一次確認匯入（搭配原 Workspace v9.6.4）
取代 V0.5.0 的步驟 5–6：核對預覽與目的環境，勾選確認後按「匯入 Workspace 並儲存」。
自動切回原 Case、填入 JSON、核對同一 document/Case/MRN 及既有草稿、觸發既有 Apply 按鈕一次。
沿用網站既有後端驗證、儲存、非覆蓋規則與 HIS_RECORD_IMPORT_ENABLED；不呼叫 AI API。
僅在 JSON 已清空且網站回報匯入狀態後顯示完成，實際匯入或略過欄位以網站為準。
若無法確認已送出結果，不會自動重試。若僅填入草稿未送出，請核對後手動 Apply 或清空草稿。
已提交的預覽不能重複送出。原網站無需重新部署，Apply 按鈕仍保留作備用。
本機模擬測試不等同實際 Edge / Gradio / Railway 整合測試。


V0.6.0 — HTML 檢查擷取（Workspace v9.6.4 不變）
- 延續 V0.5.2，新增 examination.js。本機預覽一般 LAB、Culture/Anti、Imaging、Pathology。
- 日期範圍：一般 LAB 近一個日曆月；Culture/Anti、Imaging 近六個月；Pathology 近一年（收件日）。門急住不變。
- LAB 非累積報告：逐一開啟已掃描的驗事件，每份表格依欄位及列日期解析，不固定檢驗名稱。Culture 反向表格、藥敏按同一檢體及培養項目對應，無法唯一對應時標記。
- 影核讀取已確認的 XrayTextViewer 表格；病理讀取 Pathology 表格，保留 Pending、原文與日期。
- PDF 類事件電／鏡／超僅計數、暫不開啟，不存取 PDF Viewer，不繞過權限。未知模板標記未擷取。
- 一年 TimeLine DOM 掃描不是完整歷史事件清單；實際日期仍在讀取後篩選。未推估座標日期，不用相同座標去重。
- 新增檢查資料僅保存在本次本機預覽記憶體中，關閉或清除即移除。不傳入 Workspace；原 V0.5.2 一次確認匯入只傳門急住。
- 安裝：備份 V0.5.2，覆蓋資料夾，edge://extensions/ 重新載入，重新整理 Portal 和 Workspace。僅在院方核准的環境測試。
- 測試：tests/test_examination.py、tests/test_exam_ranges.js 使用虛構資料；原有測試保留。尚未於真實 Portal 執行端到端驗證。

V0.6.1 — 門急住收合、檢查結果匯入（Workspace v9.6.4 不變）
- Admission/OPD/ER 預設收合，每筆亦可展開；頁面快速跳轉。
- 檢查結果沿用既有 labs 欄位，保留原文及日期；既有欄位不覆蓋，500,000 字元總上限不截斷。
- PDF 事件仍只統計，不自動讀取瀏覽器受限 PDF。新增人工複製文字、核對病歷號及日期（近半年）、本機預覽、移除功能。僅在院方允許時操作。
- 不新增權限、網路呼叫或 AI 呼叫，未確認不匯入。

V0.6.2 PDF 自動擷取測試版（本包不含 PDF.js，需一次安裝）
- 門急住、LAB、Culture、影像、病理及原本匯入機制保留；不改 Workspace v9.6.4。
- 本包需先在已核准可自動處理 PDF 的環境執行 install_pdfjs.ps1。腳本只下載 Mozilla 公開 npm 套件，不讀取 Portal 或病歷；不安裝全域 Node 套件。若無網路或未核准，保留手動補入。
- PowerShell 在解壓後的擴充功能資料夾執行： powershell -NoProfile -File .\install_pdfjs.ps1
  若院方限制腳本，請勿繞過限制，改請管理者協助。
- 重新載入擴充功能。新版辨識電／鏡／超，逐筆開啟；只有普通可見的同來源 PDF URL、已正常存取的 PDF MIME 類型，才嘗試本機解析。不從受保護 Chrome PDF Viewer 的 original-url 取網址，不使用密碼，不繞過限制，不做 OCR。
- 若 PDF 有禁止複製限制、密碼、無法解析、來源無法確認、日期或 MRN 不明，會列出原因並跳過；MRN 明確不符時停止。未識別的其他時間軸代號暫不自動開啟。
- PDF 近半年；需有明確 MRN 與檢查日期（電類若僅有唯一日期時間，可暫用該日期供人工核對）。完整文字保留原始判讀，非波形判讀。複製限制及其他院方政策仍需遵守。最多 8MB、30 頁、10 萬字元每份。
- PDF 自動及手動文字均顯示於 PDF report，匯入前與原文核對，再由使用者一次確認至 Labs / Imaging；不覆蓋既有欄位、不自動 Generate。
- 目前開發環境無法下載 PDF.js；僅測試接口、模擬 PDF.js 解析與既有回歸，未驗證真實 PDF.js、Edge 或 Portal 端到端。此版為條件式測試版，不是已完成的自動擷取穩定版。

V0.6.3 — PDF 巢狀 iframe 來源辨識修正版
- 依實機 Console 結果：iframe1 是可讀 HTML 報告頁，內含正常 PDF endpoint iframe。取消外層 document 必須 complete 的限制，僅檢查已可正常讀取的同來源 HTML 中可見的新 PDF 來源。
- 不讀取受保護 Viewer 內部或 original-url，不改權限、不猜測 URL；舊來源、隱藏來源、多來源、無法存取皆略過並分類提示。保留 PDF.js 複製權限、日期、MRN 核對及手動備援。
- 覆蓋 V0.6.2 後保留已安裝的 vendor/pdfjs 目錄，重新載入，不需要重新安裝或更新網站。
- 模擬來源測試 tests/test_pdf_source063.js；真實 Portal 及 PDF.js 端到端仍需驗證。

V0.6.4 — PDF 存取診斷版
- 不改 PDF 來源、請求、重新導向、權限檢查或其他擷取及匯入機制。僅區分 HTTP 狀態、HTML/其他 MIME、無 body、檔頭不符、請求失敗及逾時等情境。
- 診斷不記錄網址、SESSION、回應原文或病人資訊，不額外請求、不重試替代來源。若權限拒絕，請使用院方核准的匯出或人工補入方式。
- 保留 vendor/pdfjs，不需要更新 Workspace。模擬測試不等同真實 Portal 存取測試。


V0.6.5 — 同來源正常重新導向相容性測試版
- 實機 Network 顯示 Portal 原生 document 請求 302 後 200；舊版 redirect:error 可能造成 fetch 失敗。
- 使用 mode:same-origin、credentials:same-origin、redirect:follow，僅接受同來源已確認 PDF endpoint 的最終 URL；不讀取其他回應 body。原有 HTTP/MIME/檔頭、權限、MRN、日期檢查維持不變。
- 不新增權限，不變更來源、cookie、認證或瀏覽器安全設定，不讀取受保護 Viewer、不重試替代網址。拒絕或無法解析時仍略過。
- 保留 vendor/pdfjs；不需更新 Workspace。僅限院方核准自動處理 PDF 的環境。
- 模擬測試 tests/test_pdf_source065.js；真實 Portal PDF 取得與 PDF.js 解析尚未驗證。

V0.6.6 — PDF 欄位容錯與解析限制診斷
- PDF 自動擷取沿用已確認的時間軸病人、同來源及新報告來源核對。PDF 文字缺少 MRN 不再拒絕；明確不符仍停止。手動補入及 Workspace Case 核對維持原規則。
- 日期明確仍使用既有半年篩選；缺少或無法唯一確認時保留原文並標為日期未確認，不猜日期。這些報告未能套用半年篩選，可在原有一次人工確認匯入前檢視或移除。
- 單份上限維持 8 MiB、30 頁及 100,000 字元，分開顯示檔案大小、頁數、無文字、文字長度錯誤。未放寬權限或重試其他來源。
- 原有門急住、LAB、Culture、Imaging、Pathology、一次確認匯入及 PDF 權限檢查不變。保留原 vendor/pdfjs 資料夾。

V0.6.7 — PDF 時間軸提示日期與長報告
- 使用 MAIN world 讀取已掃描 PDF 方框的 DOM title 或 vis-timeline getTitle() 顯示提示。只讀日期，不列舉隱藏病歷或變更權限。以短暫 DOM 標記核對原方框；若重繪、標記消失、日期不明或多日期則回退至 PDF 文字日期／日期未確認。未改門急住、LAB、影像、病理日期規則。
- 可確認的時間軸日期優先作為事件日期；若 PDF 內日期不同，兩者並列註記，依時間軸日期進行半年篩選。
- PDF 1–30 頁仍全部讀取；31 頁以上只讀前 5 頁，預覽及匯入皆註明原總頁數與未讀頁面。8 MiB 檔案、100,000 字元及原逾時上限不變。
- 複製權限、明確病歷號不符停止、既有人工確認匯入皆保留。
- 實際 Portal vis-timeline 版本及 PDF.js 真實檔案仍須實機驗證；未變更 Workspace v9.6.4。

V0.6.8 — 日期預篩效能測試版（由 V0.6.7 增量修改）
- MAIN world 讀取已渲染的事件提示日期；原有範圍、身分／權限核對、PDF 解析、匯入均保留。
- PDF 提示日期明確時，超出既定半年範圍不開啟；OPD/ER 與影像在日期下限前 7 天以外才提前排除。邊界緩衝及日期不明事件仍讀取，以實際報告日期做原本的篩選。住院、LAB（含 Culture/Anti）、病理一律不新增日期預排除。
- 提示日期衝突、無法取得或不合法，回退逐筆讀取；保留 DOM 原始索引，避免略過事件後點錯下一筆。
- 預覽新增各類提前排除筆數、日期提示辨識及保守保留筆數。掃描仍以 1Y+Stack 的已渲染事件為限。
- 非 PDF 提示日期語意仍需實機比對；7 天緩衝不是完整性保證。若有遺漏，先回復已驗證的 V0.6.7。
- 不需更新 Workspace 或重新安裝 PDF.js；保留 vendor/pdfjs。

V0.7 — 手術與治療 PDF 本機預覽測試版
- 外／導／化／放事件以既有 PDF 文字解析與 tooltip 日期流程處理；近一年，日期不明保留並標示。
- 手術、化療、放療僅接受正常可見、同來源 SimpleInfoShowUsingPlaceHolder.aspx 的 EMRRecordSeries 及對應已確認 EMRRecord 代碼；導管使用既有 PDF endpoint。未從瀏覽器保護的 Viewer 讀取 original-url、不猜測網址、不更改權限。未確認實際可存取性，若回傳 HTML 或權限限制則略過。
- 新增獨立收合區塊，Treatment 類型不參與既有 Workspace 匯入；V0.7.1 再整合。
- 保留 vendor/pdfjs，原有 8 MiB／10 萬字元／超過 30 頁僅前五頁規則不變。未修改網站。

V0.7.0.1 — 手術／化療日期修正
- 手術提示優先讀取「手術開始」日期與時間；不以手術結束或 PDF 列印時間代替。
- 化療使用提示開頭事件日期，後續療程日期不視為衝突。日期衝突或缺失則保留報告待核對。
- 手術日期用於一年範圍，保留時間於預覽及日期來源；不修改 Workspace 匯入。

V0.7.1 — Workspace v9.6.5 手術／治療整合
- 手術、導管、化療、放療獨立映射 treatment_records；Stage 1/2 都會匯入，日期時間排序及部分報告標記保留，日期不明列末。保留原有 Labs / Imaging 映射及一次人工核對。
- 舊 Workspace 無 data-treatment=1 時，含手術治療的匯入會在送出前停止，不會自動丟棄內容。請先更新 main_app.py 至 v9.6.5。
- 新增預覽移除治療報告（不變更 Portal 原始資料）；移除後須重新勾選核對。
- 擷取、PDF 權限／來源、日期範圍、8 MiB／10 萬字元／超過 30 頁前 5 頁、500,000 字元匯入上限均不修改。原欄位不覆蓋、不自動 Generate。
- 保留 vendor/pdfjs，重新載入 Edge。僅在院方核准之環境使用真實資料；未核准時請用虛構測試資料。

V0.7.2 — 分頁重用及急診照會醫囑初篩
- 正常 Portal postback 後，既有時間軸分頁若文件 ID 更新、來源及病人核對通過，即可使用。不主動 reload 舊病人網址；同文件更新尚未支援。
- 只在已讀且符合日期範圍的 ER Physician orders 內初篩照會／會診字樣，僅顯示待查日期。不代表已完成照會，不自動開啟未知入口；需正式模板才可實作。
- [禁]／限制查閱仍停止擷取，不修改保護。
- 建議搭配 Workspace v9.6.6：Stage 2 空白診斷優先上次出院診斷，否則門診 Diagnosis 原文。

V0.7.3 — 獲授權正常查閱時的姓名標記相容性
- 僅將獨立 [禁]（含全形及同類括號）視為顯示標記，不額外中斷已獲授權、正常可讀取的 Portal 流程；匯入姓名時去除該標記。
- 保留明確禁止／限制查閱文字、資料不可讀、MRN、來源、分頁、PDF 權限與密碼檢查；不修改 Portal 認證、權限或確認流程。
- 沿用 Workspace v9.6.6；僅限院方已授權的自動擷取與資料處理。

V0.8.0：需 Workspace v9.7.0。個人 Settings 12 類；儲存後下次匯入套用。LAB/Culture 共用 6M 預設。OFF 在佇列前排除；2Y/4Y 擴展時間軸，較短範圍維持 1Y 顯示以避免多日期資料遺漏。日期不明之已支援 PDF 保留並提示；Others 僅適用已支援/手動補入類別，未支援格式不自動開啟。舊版 PDF 及匯入大小限制保留，無新增病歷內容簡化。
