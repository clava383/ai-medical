// Runs in the isolated extension world only on the registered Workspace host.
// A genuine click on the fixed button is required; synthetic page events cannot start Portal lookup.
(()=>{
 if(globalThis.__clinicalConnector033)return;globalThis.__clinicalConnector033=true;
 let active=false,busy=false,version=chrome.runtime.getManifest().version;
 const status=(text)=>{const el=document.getElementById('his-connector-client-status');if(el)el.textContent=text;};
 const refreshStatus=text=>{const el=document.getElementById('his-refresh-client-status');if(el)el.textContent=text;else status(text);};
 const errors={retrieval_settings:'請先更新 Workspace v9.7.0 並登入，確認 Settings 已載入／儲存後再匯入。',invalid:'請先輸入有效的病歷號。',setup:'請先在擴充套件設定 Portal 與 Workspace 網址。',his_return_ward:'無法從 Portal／急診返回病房作業，請手動返回後重試。',his_tab:'請保留唯一一個已登入的 Portal 查詢分頁。',nonempty:'表單已有資料或病歷號已變更，請核對或清空後重試。',sex:'性別單選按鈕無法驗證，請核對。',form:'找不到 v9.6.1 的 Create Case 欄位。',restricted:'偵測到明確限制查閱或基本資料不可讀，已停止；請依院方授權流程確認。',ambiguous:'病人基本資料不一致，已停止。',not_found:'未找到相符病歷號。',incomplete:'基本資料不完整或性別非 M/F。',timeout:'Portal 查詢逾時。',busy:'已有查詢執行中。',access:'無法存取分頁，請確認登入與授權。',origin:'Portal 網址已變更。',controls:'找不到 Portal 查詢欄位。',destination:'Workspace 不符登記位置。',verify:'填表驗證未通過。請勿建立 Case，先核對所有欄位。'};
 function announceVersion(){const el=document.getElementById('clinical-connector-version');if(el&&active&&el.dataset.connectorVersion!==version)el.dataset.connectorVersion=version;}
 function ready(){announceVersion();if(active&&!busy&&document.getElementById('his-import-patient'))status('Portal Connector v'+version+'：已連線，請輸入 MRN 後點 Import from Portal。');}
 chrome.runtime.sendMessage({type:'bridge:hello'}).then(r=>{active=!!r?.ok; if(active){version=r.version||version;globalThis.clinicalStatus082?.start();ready();const observer=new MutationObserver(()=>{if(document.getElementById('his-import-patient')&&document.getElementById('his-connector-client-status')){ready();observer.disconnect();}});if(!document.getElementById('his-import-patient'))observer.observe(document.documentElement,{childList:true,subtree:true});const versionObserver=new MutationObserver(announceVersion);versionObserver.observe(document.documentElement,{childList:true,subtree:true});}}).catch(()=>{});
 document.addEventListener('click',async e=>{
  if(!active||!e.isTrusted||!(e.target instanceof Element)||!e.target.closest('#his-import-patient')||!e.target.closest('button'))return;
  e.preventDefault();e.stopImmediatePropagation();if(busy)return;busy=true;status('正在查詢 Portal 並填表，請勿修改 MRN 或切換病人…');
  try{const r=await chrome.runtime.sendMessage({type:'bridge:start'});status(r?.ok?'已填入基本資料；核對後按 Create Case，再按「擷取病歷」。':`匯入失敗：${errors[r?.code]||'請確認網站設定或重新整理後重試。'}`);}catch{status('擴充套件未連線，請重新整理 Workspace。');}finally{busy=false;}
 },true);
 document.addEventListener('click',e=>{
  if(!active||!e.isTrusted||!(e.target instanceof Element)||!e.target.closest('#his-import-records')||!e.target.closest('button'))return;
  e.preventDefault();e.stopImmediatePropagation();if(busy)return;busy=true;const request=globalThis.clinicalStatus082?.begin();refreshStatus('正在查詢目前 Case 並擷取病歷，請勿切換病人…');
  void chrome.runtime.sendMessage({type:'bridge:capture'}).then(r=>{const why={import_case:'請先載入目前 Active Case，並勿切換病人。',import_disabled:'病歷匯入尚未啟用。',import_capture_version:'請先更新 Workspace 至 v9.7.13。',import_capture_state:'擷取狀態已變更，請重新操作。',import_refresh_version:'請先更新 Workspace v9.7.13。',timeline_settings:'請先載入並儲存 Settings。'};const text=r?.ok?'本次背景擷取已啟動，請查看 Workspace 進度／儲存狀態；有缺漏時再開啟 Preview。':`擷取未確認：${why[r?.code]||errors[r?.code]||r?.code||'請查看 Connector Preview 或重試。'}`;refreshStatus(text);if(!r?.ok)globalThis.clinicalStatus082?.fail(text,request);}).catch(()=>{const text='連線中斷，請先查看 Connector Preview 是否仍在擷取。';refreshStatus(text);globalThis.clinicalStatus082?.fail(text,request);}).finally(()=>{busy=false;});
 },true);
 // Discharge draft import. Status is scoped to this request/Case, not the timeline job.
 const dischargeEl=()=>document.getElementById('his-discharge-client-status');
 function dischargeCase(){
  const panel=document.getElementById('clinical-workspace-panel');if(!panel||panel.hidden||getComputedStyle(panel).display==='none')return '';
  const summary=document.getElementById('his-current-case');
  for(const li of summary?.querySelectorAll('li')||[]){const label=li.querySelector('strong');if(label?.textContent.trim()==='Case ID:')return li.textContent.trim().slice(label.textContent.length).trim();}
  return '';
 }
 function cancelDischarge(reason){
  const el=dischargeEl();if(!el?.dataset.request)return;
  delete el.dataset.request;delete el.dataset.filled;delete el.dataset.caseId;
  el.textContent=reason;
 }
 const dischargeObserver=new MutationObserver(()=>{const el=dischargeEl();if(el?.dataset.request&&el.dataset.caseId!==dischargeCase())cancelDischarge('Case 已變更，本次帶入已取消。');});
 dischargeObserver.observe(document.documentElement,{childList:true,subtree:true,characterData:true,attributes:true,attributeFilter:['hidden','style']});
 for(const type of ['input','change','click'])document.addEventListener(type,e=>{
  if(!e.isTrusted||!(e.target instanceof Element)||!dischargeEl()?.dataset.request)return;
  if(e.target.closest('#his-case-selector,#his-reload-workspace,#his-load-case,#his-logout,#his-create-case,#his-discharge-clear,#his-discharge-generate')||(['input','change'].includes(type)&&e.target.closest('#his-discharge-events,#his-discharge-date')))cancelDischarge('本次帶入已取消（Case 或出院欄位已操作），可重新擷取。');
 },true);
 document.addEventListener('click',e=>{
  if(!active||!e.isTrusted||!(e.target instanceof Element)||!e.target.closest('#his-discharge-import')||!e.target.closest('button'))return;
  e.preventDefault();e.stopImmediatePropagation();
  const el=dischargeEl(),caseId=dischargeCase();if(!el)return;
  if(busy){el.textContent='已有 Portal 查詢進行中，請稍後再試。';return;}
  if(!/^[0-9a-f-]{36}$/i.test(caseId)){el.textContent='請先載入目前 Active Case。';return;}
  busy=true;
  const request=crypto.randomUUID();el.dataset.request=request;el.dataset.caseId=caseId;delete el.dataset.filled;
  el.textContent='正在背景查詢病房作業、開啟「程」並讀取最新 Progress Note…';
  const messages={...errors,discharge_workspace_version:'請先更新 Workspace 至 v9.7.13。',import_disabled:'病歷匯入尚未啟用。',discharge_case:'Case 或頁面已變更；未帶入資料。',discharge_fields:'找不到 Discharge 欄位，請開啟 Discharge Note 後重試。',discharge_ward_date:'無法核對病房作業最上方住院紀錄的入院日期。',discharge_progress_link:'找不到該病人最上方的「程」連結。',discharge_postback:'病房／病程連結格式不符合已確認的 Portal HTML。',discharge_progress_window:'未找到指定的「程」頁面。',discharge_progress_stale:'已找到「程」視窗，但未確認新文件或病程清單重新載入；已停止，避免讀取舊病程。',discharge_progress_access:'已找到「程」視窗，但無法存取文件，請確認網站權限及登入狀態。',discharge_progress_loading:'已找到「程」視窗，但尚未載入完成。',discharge_progress_ambiguous:'找到多個新病程視窗，無法唯一確認。',discharge_progress_header:'無法辨識病程頁的病人及入院日期表頭。',discharge_patient_mismatch:'病程頁病歷號不符，已停止擷取。',discharge_stay_mismatch:'病程頁入院日期不符，已停止擷取。',discharge_note_missing:'找不到可讀取的 Progress Note / Weekly。',discharge_note_link:'最新病程連結格式不符。',discharge_note_list_date:'無法辨識左側病程清單日期。',discharge_note_changed:'最新病程已變更，未讀取其他紀錄。',discharge_note_not_ready:'未取得完整病程日期及內容；請確認頁面載入。',discharge_note_date:'病程日期未能確認或不符左側清單／住院日期。',discharge_note_stale:'病程未確認更新，避免讀取舊紀錄。',discharge_note_size:'病程內容超過完整帶入上限；請手動複製。',discharge_existing:'出院日期或 Final week events 已有不同內容，兩欄皆未覆蓋；如需重新帶入，先核對並清空衝突欄位。',discharge_fill_verify:'帶入驗證未通過，請檢查目前欄位。',discharge_access:'無法完成病程擷取，請核對 Portal 頁面及權限。'};
  function finish(text){const dest=dischargeEl();if(dest?.dataset.request!==request||dest.dataset.caseId!==dischargeCase())return;delete dest.dataset.request;delete dest.dataset.caseId;dest.textContent=text;}
  void chrome.runtime.sendMessage({type:'bridge:discharge',request}).then(r=>{
   finish(r?.ok?(r.changed?'已帶入最新病程（'+r.date+'）；請核對出院日期與原文。':'日期與病程內容已相同；未重複帶入。'):'未帶入：'+(messages[r?.code]||r?.code||'請重新整理 Workspace 後重試。'));
  }).catch(()=>finish('連線中斷，未確認帶入結果；請先核對欄位再重試。')).finally(()=>{busy=false;});
 },true);
 // Read-only local Progress order preview; never save it to a server or other Case.
 const orderEls=()=>({status:document.getElementById('his-progress-orders-status'),date:document.getElementById('his-progress-orders-date'),lab:document.getElementById('his-progress-orders-lab'),image:document.getElementById('his-progress-orders-image')});
 const taipeiISO=()=>new Intl.DateTimeFormat('en-CA',{timeZone:'Asia/Taipei',year:'numeric',month:'2-digit',day:'2-digit'}).formatToParts(new Date()).filter(p=>['year','month','day'].includes(p.type)).map(p=>p.value).join('-');
 let ordersCase='',ordersDay='',ordersStatusNode=null;
 function clearOrders(reason){
  const el=orderEls();if(!el.status)return;
  delete el.status.dataset.request;
  if(el.lab)el.lab.value='';if(el.image)el.image.value='';el.status.textContent=reason;
 }
 function syncOrders(){
  const el=orderEls();if(!el.status||!el.date)return;
  const id=dischargeCase();
  if(!el.date.value)el.date.value=taipeiISO();
  if(el.status!==ordersStatusNode||ordersCase!==id){
   ordersStatusNode=el.status;ordersCase=id;el.date.value=taipeiISO();
   ordersDay=el.date.value;clearOrders('請載入 Case 後擷取當日醫令（1 天）。');
  }else if(ordersDay!==el.date.value){ordersDay=el.date.value;clearOrders('日期已變更，請重新擷取醫令。');}
 }
 new MutationObserver(syncOrders).observe(document.documentElement,{childList:true,subtree:true,characterData:true,attributes:true,attributeFilter:['hidden','style']});
 for(const type of ['click','input','change'])document.addEventListener(type,e=>{
  if(!e.isTrusted||!(e.target instanceof Element))return;
  if(e.target.closest('#his-case-selector,#his-reload-workspace,#his-load-case,#his-logout,#his-create-case'))clearOrders('Case 操作已取消本次擷取，請重新查詢。');
  if(type!=='click'&&e.target.closest('#his-progress-orders-date'))syncOrders();
 },true);
 const orderErrors={...errors,orders_workspace_version:'請更新 Workspace 至 v9.7.19。',import_disabled:'病歷匯入尚未啟用。',orders_case:'Case 或日期已變更，未帶入。',orders_ward_date:'無法核對最上方住院紀錄的入院日。',orders_link:'找不到已確認的「診」連結。',orders_window:'找不到診療醫令頁；請核對是否已開啟、並提供不含 SESSION 的頁面路徑。',orders_stale:'找到醫令頁，但無法確認已重新載入；避免讀取舊資料。',orders_header:'醫令頁表頭格式未確認；請提供去識別化的病人／入院日表頭 HTML。',orders_patient_mismatch:'醫令頁病歷號不符，停止。',orders_stay_mismatch:'醫令頁入院日期不符，停止。',orders_ambiguous:'有多個符合的醫令頁，無法唯一確認。',orders_date:'日期不正確或早於本次入院日。',orders_query_controls:'查詢條件（預計日／日期／1 天）未通過核對。',orders_query_stale:'查詢後未確認醫令表格更新。',orders_size:'醫令超過預覽上限。',orders_access:'無法完成診療醫令擷取，請核對登入及權限。'};
 function formatOrders(rows){
  return rows.map((r,i)=>[String(i+1)+'. '+r.name+(r.code?' ['+r.code+']':''),[['類別',r.type],['檢體',r.specimen],['檢查單號',r.number],['狀態',r.status],['階段',r.stage],['預計時間',r.planned],['備註',r.note],['核對',r.dateWarning]].filter(x=>x[1]).map(x=>x.join('：')).join(' | ')].filter(Boolean).join('\n')).join('\n\n');
 }
 document.addEventListener('click',e=>{
  if(!e.isTrusted||!(e.target instanceof Element)||!e.target.closest('#his-progress-orders-fetch'))return;
  e.preventDefault();e.stopImmediatePropagation();syncOrders();
  const el=orderEls(),caseId=dischargeCase(),date=el.date?.value;
  if(!el.status)return;
  if(!active){el.status.textContent='尚未連線；請更新 Connector V0.8.13 並重新整理。';return;}
  if(busy){el.status.textContent='已有 Portal 查詢進行中，請稍後。';return;}
  if(!/^[0-9a-f-]{36}$/i.test(caseId)||!date){el.status.textContent='請先載入 Active Case 並選擇日期。';return;}
  busy=true;clearOrders('正在背景查詢「診」及當日檢查醫令…');
  const request=crypto.randomUUID();el.status.dataset.request=request;
  const valid=()=>{const now=orderEls();return now.status===el.status&&now.status.dataset.request===request&&dischargeCase()===caseId&&now.date?.value===date;};
  void chrome.runtime.sendMessage({type:'bridge:progress-orders',request}).then(r=>{
   if(!valid())return;delete el.status.dataset.request;
   if(!r?.ok){el.status.textContent='未帶入：'+(orderErrors[r?.code]||r?.code||'請核對 Portal 頁面。');return;}
   el.lab.value=formatOrders(r.lab);el.image.value=formatOrders(r.image);
   const summary='預計日 '+date.replaceAll('-','/')+'｜已辨識檢查醫令 I '+r.lab.length+' 筆、檢查醫令 II '+r.image.length+' 筆。';
   el.status.textContent=summary+(r.warnings.length?' 有 '+r.warnings.length+' 項核對提示：'+[...new Set(r.warnings)].join('；'):' 請核對原始醫令；不代表已完成檢查。');
  }).catch(()=>{if(valid()){delete el.status.dataset.request;el.status.textContent='連線中斷，未確認結果；請重新擷取。';}}).finally(()=>{busy=false;});
 },true);
 // Vital Sign raw retrieval preview. Separate from the planned-date query:
 // the native graph has its own displayed period, and no results are persisted.
 const vitalEls=()=>({status:document.getElementById('his-progress-vitals-status'),records:document.getElementById('his-progress-vitals-records'),io:document.getElementById('his-progress-vitals-io'),meds:document.getElementById('his-progress-vitals-meds')});
 let vitalsCase='',vitalsStatusNode=null;
 function clearVitals(reason){
  const el=vitalEls();if(!el.status)return;delete el.status.dataset.request;
  for(const field of [el.records,el.io,el.meds])if(field)field.value='';
  el.status.textContent=reason;
 }
 function syncVitals(){
  const el=vitalEls();if(!el.status)return;
  const id=dischargeCase();
  if(el.status!==vitalsStatusNode||id!==vitalsCase){vitalsStatusNode=el.status;vitalsCase=id;clearVitals('請載入 Case 後擷取生命徵象（Portal 圖表顯示區間）。');}
 }
 new MutationObserver(syncVitals).observe(document.documentElement,{childList:true,subtree:true,characterData:true,attributes:true,attributeFilter:['hidden','style']});
 for(const type of ['click','input','change'])document.addEventListener(type,e=>{
  if(e.isTrusted&&e.target instanceof Element&&e.target.closest('#his-case-selector,#his-reload-workspace,#his-load-case,#his-logout,#his-create-case'))clearVitals('Case 操作已取消本次預覽，請重新擷取。');
 },true);
 const vitalErrors={...errors,vitals_workspace_version:'請更新 Workspace 至 v9.7.19。',import_disabled:'病歷匯入尚未啟用。',vitals_case:'Case 已變更或未載入，未帶入。',vitals_ward_date:'無法核對最上方住院紀錄入院日。',vitals_link:'找不到已確認的「生」連結。',vitals_window:'找不到生命徵象頁；請提供不含 SESSION 的頁面路徑。',vitals_stale:'無法確認生命徵象頁已重新載入，避免讀取舊資料。',vitals_header:'醫令頁病人身分／入院日期表頭未確認。',vitals_patient_mismatch:'生命徵象頁病歷號不符，停止。',vitals_stay_mismatch:'生命徵象頁入院日期不符，停止。',vitals_ambiguous:'有多個符合生命徵象頁，無法唯一確認。',vitals_update:'未確認處方／藥物勾選後的頁面更新，請核對目前「生」頁。',vitals_control:'找不到可操作的處方／I/O／藥物控制項。',vitals_io_control:'找不到 I/O 勾選項目。',vitals_category_control:'找不到藥物種類勾選項目。',vitals_size:'資料超過原始預覽上限。',vitals_access:'無法完成生命徵象擷取，請核對 Portal 登入及權限。'};
 const formatVitals=rows=>rows.map(r=>[r.time,r.label+'：'+r.value,r.note?'備註：'+r.note:''].filter(Boolean).join(' | ')).join('\n');
 function formatMedication(rows,calendar){
  const byDrug=new Map();
  for(const r of rows){
   if(!byDrug.has(r.drug))byDrug.set(r.drug,{product:r.product,rx:[],mar:[]});
   const item=byDrug.get(r.drug);
   if(r.kind==='prescription')item.rx.push((r.from||r.to?'圖表區段 '+(r.from||'?')+' ~ '+(r.to||'?')+'｜':'')+r.detail);
   else item.mar.push((r.day?'圖表 '+r.day+'｜':'圖表日期未辨識｜')+r.detail);
  }
  const groups=[];
  for(const [drug,item] of byDrug)groups.push([drug+(item.product&&item.product!==drug?' ('+item.product+')':''),...item.rx.map(v=>'[處方] '+v),...item.mar.map(v=>'[MAR] '+v)].join('\n'));
  return (calendar.length?'圖表日期：'+calendar.join(' / ')+'\n\n':'')+groups.join('\n\n');
 }
 document.addEventListener('click',e=>{
  if(!e.isTrusted||!(e.target instanceof Element)||!e.target.closest('#his-progress-vitals-fetch'))return;
  e.preventDefault();e.stopImmediatePropagation();syncVitals();
  const el=vitalEls(),caseId=dischargeCase();if(!el.status)return;
  if(!active){el.status.textContent='尚未連線；請更新 Connector V0.8.13 並重新整理。';return;}
  if(busy){el.status.textContent='已有 Portal 查詢進行中，請稍後。';return;}
  if(!/^[0-9a-f-]{36}$/i.test(caseId)){el.status.textContent='請先載入 Active Case。';return;}
  busy=true;clearVitals('正在背景查詢「生」、顯示處方、勾選 I/O 及藥物種類…');
  const request=crypto.randomUUID();el.status.dataset.request=request;
  const valid=()=>{const now=vitalEls();return now.status===el.status&&now.status.dataset.request===request&&dischargeCase()===caseId;};
  void chrome.runtime.sendMessage({type:'bridge:progress-vitals',request}).then(r=>{
   if(!valid())return;delete el.status.dataset.request;
   if(!r?.ok){el.status.textContent='未帶入：'+(vitalErrors[r?.code]||r?.code||'請核對 Portal 頁面。');return;}
   el.records.value=formatVitals(r.records);el.io.value=r.io.join('\n');el.meds.value=formatMedication(r.meds,r.calendar);
   const rx=r.meds.filter(x=>x.kind==='prescription').length,mar=r.meds.filter(x=>x.kind==='MAR').length;
   el.status.textContent='已辨識生命徵象／評估 '+r.records.length+' 筆、I/O '+r.io.length+' 行、處方 '+rx+' 個、MAR '+mar+' 個圖表標記。'+(r.warnings.length?' 核對提示：'+r.warnings.join('；'):' 請核對 Portal 原始資料。');
  }).catch(()=>{if(valid()){delete el.status.dataset.request;el.status.textContent='連線中斷，未確認結果；請重新擷取。';}}).finally(()=>{busy=false;});
 },true);
 // Create Case is deliberately not intercepted; only the explicit capture button starts collection.
})();
