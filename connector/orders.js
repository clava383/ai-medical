// Progress prototype: read-only native planned-date order query. No result/MAR inference.
function openTreatOrder(origin,mrn,latestDate){
 const bad=code=>({ok:false,code}),norm=s=>String(s??'').normalize('NFKC').trim().replace(/\s+/g,' ');
 if(location.origin!==origin||!/^\d{1,32}$/.test(mrn))return bad('origin');
 const day=s=>{const m=norm(s).match(/^(\d{4})[/-](\d{1,2})[/-](\d{1,2})$/);if(!m)return '';const d=new Date(Date.UTC(+m[1],+m[2]-1,+m[3]));return d.getUTCFullYear()===+m[1]&&d.getUTCMonth()===+m[2]-1&&d.getUTCDate()===+m[3]?d.toISOString().slice(0,10):'';};
 const visible=e=>!!e?.getClientRects().length&&getComputedStyle(e).visibility==='visible'&&!e.closest('[hidden],[aria-hidden="true"]');
 const expected=day(latestDate);if(!expected)return bad('orders_ward_date');
 const links=[...document.querySelectorAll('a[id^="NTUHWeb1_QueryInPatientPersonAccountControl1_DataGridAccountList_"][id$="_LinkTreatOrder"]')].filter(a=>visible(a)&&norm(a.innerText)==='診'&&a.title==='診療醫令');
 const bound=links.filter(a=>a.closest('tr')&&[...a.closest('tr').cells].some(c=>visible(c)&&norm(c.innerText)===mrn));
 const a=bound[0],row=a?.closest('tr');
 if(!a||bound.filter(x=>x.closest('tr')===row).length!==1)return bad('orders_link');
 if(![...row.cells].some(c=>visible(c)&&day(c.innerText)===expected))return bad('orders_ward_date');
 if(/禁止查閱|限制查閱|無權限|未授權/.test(row.innerText))return bad('restricted');
 const post=(a.getAttribute('href')||'').match(/^javascript:\s*__doPostBack\('([A-Za-z0-9_$]+)',''\)\s*;?$/);
 if(!/^NTUHWeb1_QueryInPatientPersonAccountControl1_DataGridAccountList_ctl\d+_LinkTreatOrder$/.test(a.id)||!post||post[1].replace(/\$/g,'_')!==a.id||typeof window.__doPostBack!=='function')return bad('orders_link');
 setTimeout(()=>{if(a.isConnected&&visible(a)&&a.closest('tr')===row&&[...row.cells].some(c=>norm(c.innerText)===mrn)&&[...row.cells].some(c=>day(c.innerText)===expected))a.click();},80);
 return {ok:true,admissionDate:expected};
}

// Standalone injected page function. Detect the supplied form by exact IDs;
// no assumed path, opener, window adjacency, or arbitrary search across order text.
function treatOrderPage(origin,mrn,admissionDate,queryDate,request,mode){
 const bad=code=>({ok:false,code}),prefix='NTUHWeb1_DisplayPatientOrdersUI1_';
 const norm=s=>String(s??'').normalize('NFKC').trim().replace(/\s+/g,' ');
 const get=s=>document.getElementById(prefix+s);
 const radio=get('rblSearchType_2'),start=get('txbStartDate'),days=get('txbQueryDays'),submit=get('btnQuery');
 const panels=()=>['PatientLabOrders1','PatientRadOrders1'].map(p=>get(p+'_uPnlOrders'));
 if(location.origin!==origin)return bad('origin');
 if(!radio||radio.type!=='radio'||radio.value!=='PlanDate'||!start||start.type!=='text'||!days||days.type!=='text'||!submit||submit.type!=='submit'||submit.value!=='查詢')return bad('orders_form');
 if(document.readyState!=='complete')return bad('orders_loading');
 const day=s=>{const m=norm(s).match(/^(\d{4})[/-](\d{1,2})[/-](\d{1,2})$/);if(!m)return '';const d=new Date(Date.UTC(+m[1],+m[2]-1,+m[3]));return d.getUTCFullYear()===+m[1]&&d.getUTCMonth()===+m[2]-1&&d.getUTCDate()===+m[3]?d.toISOString().slice(0,10):'';};
 const key='__clinicalOrders0812';
 const stop=()=>{const s=window[key];if(s){s.observer?.disconnect();try{s.prm?.remove_endRequest(s.end);if(s.begin)s.prm?.remove_beginRequest(s.begin);}catch{}delete window[key];}};
 const arm=kind=>{
  stop();const old=panels(),s={request,kind,changed:false,submitted:false};
  s.observer=new MutationObserver(()=>{const current=panels();if((kind==='open'||(s.submitted&&!s.prm))&&current.some((p,i)=>p!==old[i]&&p))s.changed=true;});
  s.observer.observe(document.documentElement,{childList:true,subtree:true});
  try{const prm=window.Sys?.WebForms?.PageRequestManager?.getInstance();if(prm){s.prm=prm;s.begin=(_sender,args)=>{s.queryStarted=kind==='query'&&s.submitted&&args?.get_postBackElement?.()===submit;};s.end=(_sender,args)=>{if((kind==='open'||s.queryStarted)&&!args?.get_error?.())s.changed=true;s.queryStarted=false;};prm.add_beginRequest(s.begin);prm.add_endRequest(s.end);}}catch{}
  window[key]=s;
 };
 if(mode==='arm-open'){arm('open');return {ok:true};}
 if(mode==='clear'){if(window[key]?.request===request)stop();return {ok:true};}
 const head=norm((document.body?.innerText||'').split('\n').slice(0,40).join(' '));
 if(/禁止查閱|限制查閱|無權限|未授權|權限不足/.test(head))return bad('restricted');
 const re=/\([^()]*\)\s*(\d{1,32})\s*入(?:院(?:日(?:期)?)?)?\s*[:：]?\s*(\d{4}[/-]\d{1,2}[/-]\d{1,2})(?!\d)/g;
 const headers=[...new Map([...head.matchAll(re)].map(m=>{const h={id:m[1],day:day(m[2])};return [h.id+'|'+h.day,h];})).values()];
 if(headers.length!==1)return bad('orders_header');
 if(headers[0].id!==mrn)return bad('orders_patient_mismatch');
 if(headers[0].day!==admissionDate)return bad('orders_stay_mismatch');
 const changed=window[key]?.request===request&&window[key]?.changed===true;
 if(mode==='probe')return {ok:true,changed};
 if(!day(queryDate)||day(queryDate)!==queryDate||queryDate<admissionDate)return bad('orders_date');
 if(mode==='query'){
  // Selecting this actual radio must not silently navigate or change the selected patient.
  if(!radio.checked)radio.click();
  if(!radio.checked||!radio.isConnected||!start.isConnected||!days.isConnected||!submit.isConnected)return bad('orders_query_controls');
  const set=(el,value)=>{Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(el,value);el.dispatchEvent(new Event('input',{bubbles:true}));el.dispatchEvent(new Event('change',{bubbles:true}));};
  set(start,queryDate.replace(/-/g,'/'));set(days,'1');
  if(!radio.checked||day(start.value)!==queryDate||days.value.trim()!=='1'||submit.disabled)return bad('orders_query_controls');
  arm('query');
  setTimeout(()=>{if(radio.isConnected&&start.isConnected&&days.isConnected&&submit.isConnected&&radio.checked&&day(start.value)===queryDate&&days.value.trim()==='1'&&!submit.disabled&&window[key]?.request===request){window[key].submitted=true;submit.click();}},80);
  return {ok:true};
 }
 if(mode!=='read')return bad('orders_form');
 if(!radio.checked||day(start.value)!==queryDate||days.value.trim()!=='1')return bad('orders_query_controls');
 // Retain every visible row, including cancelled/held orders, and explicit
 // planned date / status. A request is not a report, nor proof of administration.
 const categories=['PatientLabOrders1','PatientRadOrders1'],result={lab:[],image:[],warnings:[]};
 for(let i=0;i<2;i++){
  const category=categories[i],panel=get(category+'_uPnlOrders'),dest=i?'image':'lab';
  if(!panel){result.warnings.push((i?'檢查醫令 II':'檢查醫令 I')+'：未找到已確認的醫令區塊，不能判定無醫令。');continue;}
  const table=panel.querySelector('table');
  if(!table){result.warnings.push((i?'檢查醫令 II':'檢查醫令 I')+'：沒有可確認的醫令表格，請核對是否為空。');continue;}
  for(const row of table.querySelectorAll('tbody > tr')){
   const names=[...row.querySelectorAll('[id$="_lblOrderName"]')].filter(e=>new RegExp('^'+prefix+category+'_lvwOrders_ctrl\\d+_lblOrderName$').test(e.id));
   if(names.length!==1){if(norm(row.innerText))result.warnings.push((i?'檢查醫令 II':'檢查醫令 I')+'：有未辨識的表格列。');continue;}
   const name=names[0],base=name.id.slice(0,-'lblOrderName'.length),field=s=>row.querySelector('[id="'+base+s+'"]');
   const value=s=>norm(field(s)?.textContent);
   const order={name:norm(name.textContent),code:norm(name.title),type:value('lblOrderType'),specimen:value('lblSpecimen'),note:value('lblSpecialNote'),number:value('lblRequestSheetNo'),status:value('lblOrderStatus'),stage:value('lblOrderStage'),planned:value('lblPlanExecuteDateTime')};
   if(!order.name){result.warnings.push('醫令名稱空白，請核對。');continue;}
   const actual=day(order.planned.split(' ')[0]);
   if(actual!==queryDate){order.dateWarning=actual?'預計日不在本次範圍':'預計日不明';result.warnings.push((i?'檢查醫令 II':'檢查醫令 I')+'：'+order.dateWarning+'，保留原始醫令供核對。');}
   result[dest].push(order);
  }
 }
 if(JSON.stringify(result).length>400000)return bad('orders_size');
 return {ok:true,changed,...result};
}

function workspaceOrdersTarget(origin,request,expectedId=null,expectedMrn=null,expectedDate=null){
 const bad=code=>({ok:false,code});
 if(location.origin!==origin||document.title.trim()!=='Clinical AI Workspace')return bad('destination');
 const approval=document.getElementById('his-v05-approval');
 if(approval?.dataset.enabled!=='1')return bad('import_disabled');
 if(approval.dataset.progressOrders!=='1')return bad('orders_workspace_version');
 const panel=document.getElementById('clinical-workspace-panel'),status=document.getElementById('his-progress-orders-status');
 if(!panel||panel.hidden||getComputedStyle(panel).display==='none'||status?.dataset.request!==request)return bad('orders_case');
 const summary=document.getElementById('his-current-case'),values={};
 for(const li of summary?.querySelectorAll('li')||[]){const label=li.querySelector('strong');if(label)values[label.textContent.trim()]=li.textContent.trim().slice(label.textContent.length).trim();}
 const caseId=values['Case ID:'],mrn=values['病歷號 MRN:'],date=document.getElementById('his-progress-orders-date')?.value;
 if(!/^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i.test(caseId||'')||!/^\d{1,32}$/.test(mrn||'')||values['Status:']!=='Active'||(expectedId&&caseId!==expectedId)||(expectedMrn&&mrn!==expectedMrn)||(expectedDate&&date!==expectedDate))return bad('orders_case');
 if(!/^\d{4}-\d{2}-\d{2}$/.test(date||''))return bad('orders_date');
 return {ok:true,caseId,mrn,date};
}
async function ordersWorkflow(sender,request,c){
 const tabId=sender.tab.id,doc=sender.documentId;let guard=null;
 const touched=new Map();
 try{
  const p=await run(tabId,workspaceOrdersTarget,[c.workspace.origin,request],doc);
  if(!p?.result?.ok||p.documentId!==doc)return p?.result?.ok?bad('orders_case'):p?.result||bad('orders_case');
  const {mrn,caseId,date}=p.result;
  const ward=await findWardTab(c,tabId);if(!ward.ok)return ward;
  guard=await makeForegroundGuard([ward.tabId],tabId);
  const patient=await lookup(ward.tabId,mrn,c.his);
  if(!patient.ok)return patient;
  if(patient.patient?.mrn!==mrn)return bad('orders_patient_mismatch');
  const latest=patient.dates?.[0];if(!latest)return bad('orders_ward_date');
  const current=async()=>{const r=await run(tabId,workspaceOrdersTarget,[c.workspace.origin,request,caseId,mrn,date],doc);return r?.documentId===doc&&r?.result?.ok;};
  if(!await current())return bad('orders_case');
  const sameOrigin=t=>{try{return t.id!==ward.tabId&&t.id!==tabId&&new URL(t.url).origin===c.his.origin;}catch{return false;}};
  const before=new Map(),prior=new Map();
  for(const t of (await chrome.tabs.query({})).filter(sameOrigin)){
   try{const r=await run(t.id,treatOrderPage,[c.his.origin,mrn,'',date,request,'arm-open'],null,'MAIN');if(r?.documentId){before.set(t.id,r.documentId);if(r.result?.ok){prior.set(t.id,r.documentId);touched.set(t.id,r.documentId);guard.track(t.id);}}}catch{}
  }
  // Snapshot existing tab IDs even if injection failed; do not treat inaccessible
  // old tabs as fresh merely because they become readable later.
  const known=new Set((await chrome.tabs.query({})).map(t=>t.id));
  const opened=await run(ward.tabId,openTreatOrder,[c.his.origin,mrn,latest],patient.documentId,'MAIN');
  if(!opened?.result?.ok||opened.documentId!==patient.documentId)return opened?.result?.ok?bad('orders_link'):opened?.result||bad('orders_link');
  const admission=opened.result.admissionDate;
  if(date<admission)return bad('orders_date');
  const args=mode=>[c.his.origin,mrn,admission,date,request,mode];
  let target=null,last='orders_window',deadline=Date.now()+24000;
  while(Date.now()<deadline&&!target){
   await wait(450);if(!await current())return bad('orders_case');
   const hits=[];
   for(const t of (await chrome.tabs.query({})).filter(sameOrigin)){
    try{
     if(t.status!=='complete')continue;
     const r=await run(t.id,treatOrderPage,args('probe'),null,'MAIN');
     if(!r?.documentId||r.result?.code==='orders_form')continue;
     const fresh=!known.has(t.id)||(before.has(t.id)&&before.get(t.id)!==r.documentId)||(prior.get(t.id)===r.documentId&&r.result?.changed);
     if(!fresh){if(r.result?.ok)last='orders_stale';continue;}
     guard.track(t.id);await guard.restoreIfStolen(t.id);
     if(!r.result?.ok){last=r.result?.code||last;continue;}
     hits.push({id:t.id,doc:r.documentId});
    }catch{}
   }
   if(hits.length>1)return bad('orders_ambiguous');if(hits.length===1)target=hits[0];
  }
  if(!target)return bad(last);
  if(!await current())return bad('orders_case');
  const q=await run(target.id,treatOrderPage,args('query'),target.doc,'MAIN');
  if(!q?.result?.ok||q.documentId!==target.doc)return q?.result?.ok?bad('orders_query_controls'):q?.result||bad('orders_query_controls');
  touched.set(target.id,target.doc);
  deadline=Date.now()+25000;last='orders_query_stale';
  while(Date.now()<deadline){
   await wait(500);if(!await current())return bad('orders_case');
   try{
    const t=await chrome.tabs.get(target.id);if(!sameOrigin(t))return bad('origin');if(t.status!=='complete')continue;
    const r=await run(target.id,treatOrderPage,args('read'),null,'MAIN');
    if(!r?.documentId)continue;
    if(!r.result?.ok){last=r.result?.code||last;continue;}
    if(r.documentId===target.doc&&!r.result.changed)continue;
    if(!await current())return bad('orders_case');
    await guard.restoreIfStolen(target.id);
    return {ok:true,date,lab:r.result.lab,image:r.result.image,warnings:r.result.warnings};
   }catch{}
  }
  return bad(last);
 }catch{return bad('orders_access');}
 finally{for(const [id,documentId] of touched)try{await run(id,treatOrderPage,[c.his.origin,'','','',request,'clear'],documentId,'MAIN');}catch{}guard?.dispose();}
}
