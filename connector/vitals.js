// Read-only native Vital Sign chart retrieval; no order or MAR edits.
function openVitalEntry(origin,mrn,latestDate){
 const bad=code=>({ok:false,code}),norm=s=>String(s??'').normalize('NFKC').trim().replace(/\s+/g,' ');
 if(location.origin!==origin||!/^\d{1,32}$/.test(mrn))return bad('origin');
 const day=s=>{const m=norm(s).match(/^(\d{4})[/-](\d{1,2})[/-](\d{1,2})$/);if(!m)return '';const d=new Date(Date.UTC(+m[1],+m[2]-1,+m[3]));return d.getUTCFullYear()===+m[1]&&d.getUTCMonth()===+m[2]-1&&d.getUTCDate()===+m[3]?d.toISOString().slice(0,10):'';};
 const visible=e=>!!e?.getClientRects().length&&getComputedStyle(e).visibility==='visible'&&!e.closest('[hidden],[aria-hidden="true"]');
 const expected=day(latestDate);if(!expected)return bad('vitals_ward_date');
 const links=[...document.querySelectorAll('a[id^="NTUHWeb1_QueryInPatientPersonAccountControl1_DataGridAccountList_"][id$="_LinkVitalSign"]')].filter(a=>visible(a)&&norm(a.innerText)==='生'&&a.title==='生命徵象');
 const bound=links.filter(a=>a.closest('tr')&&[...a.closest('tr').cells].some(c=>visible(c)&&norm(c.innerText)===mrn));
 const a=bound[0],row=a?.closest('tr');
 if(!a||bound.filter(x=>x.closest('tr')===row).length!==1)return bad('vitals_link');
 if(![...row.cells].some(c=>visible(c)&&day(c.innerText)===expected))return bad('vitals_ward_date');
 if(/禁止查閱|限制查閱|無權限|未授權/.test(row.innerText))return bad('restricted');
 const post=(a.getAttribute('href')||'').match(/^javascript:\s*__doPostBack\('([A-Za-z0-9_$]+)',''\)\s*;?$/);
 if(!/^NTUHWeb1_QueryInPatientPersonAccountControl1_DataGridAccountList_ctl\d+_LinkVitalSign$/.test(a.id)||!post||post[1].replace(/\$/g,'_')!==a.id||typeof window.__doPostBack!=='function')return bad('vitals_link');
 setTimeout(()=>{if(a.isConnected&&visible(a)&&a.closest('tr')===row&&[...row.cells].some(c=>norm(c.innerText)===mrn)&&[...row.cells].some(c=>day(c.innerText)===expected))a.click();},80);
 return {ok:true,admissionDate:expected};
}

// All navigation and form actions use the actual existing page. Verify the
// visible patient identity before every action, including after each postback.
function vitalPage(origin,mrn,admit,request,mode,choice=''){
 const bad=code=>({ok:false,code}),get=id=>document.getElementById(id),norm=s=>String(s??'').normalize('NFKC').trim().replace(/\s+/g,' ');
 const date=s=>{const m=norm(s).match(/^(\d{4})[/-](\d{1,2})[/-](\d{1,2})$/);if(!m)return '';const d=new Date(Date.UTC(+m[1],+m[2]-1,+m[3]));return d.getUTCFullYear()===+m[1]&&d.getUTCMonth()===+m[2]-1&&d.getUTCDate()===+m[3]?d.toISOString().slice(0,10):'';};
 const wrapper=get('TPRScaleWrapper'),button=get('NTUHWeb1_btnShowPrescription'),io=get('ckbIO');
 const base='NTUHWeb1_TPRDrugSvgBox_',categories=['Antibiotics','Anodyne','Hematological','Others','MAR'];
 const chart=()=>get(base+'svgContainer');
 const key='__clinicalVitals0813';
 if(location.origin!==origin)return bad('origin');
 if(mode==='clear'){const old=window[key];if(old?.request===request){old.observer?.disconnect();try{old.prm?.remove_beginRequest(old.begin);old.prm?.remove_endRequest(old.end);}catch{}delete window[key];}return {ok:true};}
 if(!wrapper||!button||button.type!=='submit'||!['顯示處方','隱藏處方'].includes(button.value))return bad('vitals_form');
 if(document.readyState!=='complete')return bad('vitals_loading');
 const arm=(kind,el)=>{
  const old=window[key];if(old){old.observer?.disconnect();try{old.prm?.remove_beginRequest(old.begin);old.prm?.remove_endRequest(old.end);}catch{}}
  const oldChart=chart(),oldWrapper=wrapper,oldButton=button,s={request,kind,changed:false,submitted:false};
  s.observer=new MutationObserver(()=>{if((kind==='open'||(s.submitted&&!s.prm))&&(get('TPRScaleWrapper')!==oldWrapper||get('NTUHWeb1_btnShowPrescription')!==oldButton||chart()!==oldChart))s.changed=true;});
  s.observer.observe(document.documentElement,{childList:true,subtree:true});
  try{const prm=window.Sys?.WebForms?.PageRequestManager?.getInstance();if(prm){s.prm=prm;s.begin=(_sender,args)=>{s.started=kind==='open'||(s.submitted&&args?.get_postBackElement?.()===el);};s.end=(_sender,args)=>{if(s.started&&!args?.get_error?.())s.changed=true;s.started=false;};prm.add_beginRequest(s.begin);prm.add_endRequest(s.end);}}catch{}
  window[key]=s;
 };
 if(mode==='arm-open'){arm('open');return {ok:true};}
 const header='NTUHWeb1_PatientAbstractBasicInfo1_';
 const headerMrn=norm(get(header+'lblChartNo')?.textContent),headerAdmit=date(get(header+'PatientInDateLabel')?.textContent);
 if(!headerMrn||!headerAdmit)return bad('vitals_header');
 if(!/^\d{1,32}$/.test(headerMrn)||headerMrn!==mrn)return bad('vitals_patient_mismatch');
 if(headerAdmit!==admit)return bad('vitals_stay_mismatch');
 if(/禁止查閱|限制查閱|無權限|未授權|權限不足/.test((document.body?.innerText||'').split('\n').slice(0,25).join(' ')))return bad('restricted');
 const changed=window[key]?.request===request&&window[key]?.changed===true;
 const states=Object.fromEntries(categories.map(k=>[k,get(base+'ckb'+k)?.type==='checkbox'?get(base+'ckb'+k).checked:null]));
 const status={ok:true,changed,shown:button.value==='隱藏處方',io:io?.type==='checkbox'?io.checked:null,states};
 if(mode==='probe')return status;
 if(mode==='action'){
  let el;
  if(choice==='prescriptions'){if(status.shown)return status;el=button;}
  else if(choice==='IO'){if(status.io===true)return status;if(io?.type!=='checkbox')return bad('vitals_io_control');el=io;}
  else if(categories.includes(choice)){if(states[choice]===true)return status;el=get(base+'ckb'+choice);if(el?.type!=='checkbox')return bad('vitals_category_control');}
  else return bad('vitals_form');
  if(!el||el.disabled||!el.isConnected)return bad('vitals_control');
  arm(choice,el);
  // Native click only: no editing orders, no synthetic postback URL, no eval.
  setTimeout(()=>{if(el.isConnected&&!el.disabled&&window[key]?.request===request&&norm(get(header+'lblChartNo')?.textContent)===mrn&&date(get(header+'PatientInDateLabel')?.textContent)===admit){window[key].submitted=true;el.click();}},80);
  return {ok:true};
 }
 if(mode!=='read')return bad('vitals_form');
 const warnings=[],records=[],meds=[],ioLines=[];
 // Actual browser embed documents may not be descendants of the outer DOM.
 // Only traverse the known same-origin chart embeds; never fetch a guessed URL.
 const knownEmbeds=['SvgSignChart','SvgDatePrompt','SvgCode','svgIOSummery'];
 const roots=[document],ioRoots=[];
 const seen=new Set(roots);
 const add=(root,ioRoot=false)=>{if(!root||seen.has(root))return;try{const rootOrigin=root.location?.origin;if(rootOrigin&&rootOrigin!=='null'&&rootOrigin!==origin)return;}catch{return;}seen.add(root);roots.push(root);if(ioRoot)ioRoots.push(root);};
 for(let i=0;i<roots.length&&i<24;i++)for(const id of knownEmbeds){
  const root=roots[i];let el;try{el=root.getElementById?.(id)||root.querySelector?.('[id="'+id+'"]');}catch{}
  if(!el)continue;
  const isIO=id==='svgIOSummery';if(isIO&&!ioRoots.includes(el))ioRoots.push(el);
  add(el,isIO);try{add(el.contentDocument,isIO);}catch{}try{add(el.getSVGDocument?.(),isIO);}catch{}
 }
 const normalizeValue=s=>String(s??'').replace(/@~\/?(?:sub|sup)~@/gi,'').replace(/<\/?(?:sub|sup)\s*>/gi,'').trim();
 const valuesSeen=new Set(),tableSeen=new Set();
 const nameMap={TPR:'TPR (temperature/pulse/respiration)',BloodPressure:'Blood pressure (BP/MAP)',SpO2:'SpO2',PhysicalHeight:'Height',PhysicalWeight:'Weight',StoolFrequencyYesterday:'Stool frequency (yesterday)',PainIndex:'Pain score',Myodynamia:'Muscle power',ComaIndex:'GCS'};
 for(const root of roots){
  let table;try{table=root.getElementById?.('TableCode')||root.querySelector?.('[id="TableCode"]');}catch{}
  if(!table||tableSeen.has(table))continue;tableSeen.add(table);
  for(const el of table.querySelectorAll('li[id][mytime][myvalue]')){
   const m=el.id.match(/^(VitalSign|PatCondition|CustomKind|Coma)_([^_]+)_/),time=norm(el.getAttribute('mytime'));
   if(!m||!/^\d{4}\/\d{1,2}\/\d{1,2} \d{2}:\d{2}:\d{2}$/.test(time)||!date(time.split(' ')[0])){warnings.push('有生命徵象紀錄的類別或時間未辨識。');continue;}
   const kind=m[2],value=normalizeValue(el.getAttribute('myvalueform')||el.getAttribute('myvalue'));
   // "None" is a literal no-note sentinel in the supplied HTML, not a finding.
   const note=normalizeValue(el.getAttribute('mynote'));const cleanNote=/^(?:none|null)$/i.test(note)?'':note;
   if(!value){warnings.push('有生命徵象紀錄數值空白。');continue;}
   const label=norm(get('div'+m[1]+'@'+kind)?.querySelector('font')?.textContent)||nameMap[kind]||kind;
   // Same record can be reachable through nested embed and document references.
   // Dedup exact DOM record IDs, not measurements with equal values/time.
   if(valuesSeen.has(el.id))continue;valuesSeen.add(el.id);
   records.push({time,kind,label,value,note:cleanNote});
  }
 }
 records.sort((a,b)=>a.time.localeCompare(b.time)||a.kind.localeCompare(b.kind));
 if(!tableSeen.size)warnings.push('找不到生命徵象 TableCode，可能為巢狀 SVG 尚未載入或不可讀。');
 else if(!records.length)warnings.push('生命徵象資料區沒有辨識到紀錄，不代表沒有量測。');
 // I/O: the supplied snapshot had ckbIO unchecked and no confirmed aggregate table.
 // Return visible native table/axis text only when a recognizable I/O label exists.
 if(status.io!==true)warnings.push('I/O 未確認勾選。');
 else{
  const ioSeen=new Set(),ioLabel=/\b(?:intake|output|balance|urine|I\s*\/\s*O)\b|輸入量|輸出量|攝入量|排出量|總輸入|總輸出|尿量|出入量|平衡量|入量|出量|輸入|輸出/i;
  for(const root of ioRoots){
   try{
    const visible=e=>{try{return e.getClientRects().length>0&&e.ownerDocument.defaultView.getComputedStyle(e).display!=='none'&&e.ownerDocument.defaultView.getComputedStyle(e).visibility!=='hidden';}catch{return false;}};
    for(const t of root.querySelectorAll('table,svg')){
     if(ioSeen.has(t)||!visible(t))continue;ioSeen.add(t);
     const lines=t.tagName.toLowerCase()==='table'?[...t.querySelectorAll('tr')].map(tr=>[...tr.cells].map(cell=>norm(cell.innerText)).join(' | ')):[...t.querySelectorAll('text,title')].map(e=>norm(e.textContent));
     if(lines.some(line=>ioLabel.test(line))){
      if(t.tagName.toLowerCase()==='svg'){
       warnings.push('I/O SVG 原始文字尚未核對欄位與日期對應，請核對圖表。');
       ioLines.push(...[...t.querySelectorAll('text,title')].map(e=>{const value=norm(e.textContent);return value?(e.getAttribute('x')!==null?'[x='+e.getAttribute('x')+', y='+e.getAttribute('y')+'] ':'')+value:'';}).filter(Boolean));
      }else ioLines.push(...lines.filter(Boolean));
     }
    }
   }catch{}
  }
  if(!ioLines.length)warnings.push('已勾選 I/O，但未辨識到可確認的輸入輸出表格／圖表文字；請提供勾選 I/O 後的 HTML，不判定為無 I/O。');
 }
 // Prescription chart: labels and exact tooltip contents, without executing
 // SVG handlers. Dates map to explicit horizontal calendar labels; positions
 // are only chart-day assignments, never inferred medication administration.
 const svg=chart()?.querySelector('svg'),calendar=[],drugs=new Map();
 const tip=e=>{const raw=e.getAttribute('onmousemove')||e.getAttribute('onmouseover')||'';const m=raw.match(/^\s*showTip\(evt,\s*("(?:[^"\\]|\\.)*"),\s*(\d+)\)\s*;?\s*$/);if(!m)return null;try{return {text:JSON.parse(m[1]),index:Number(m[2])};}catch{return null;}};
 if(svg){
  for(const e of svg.querySelectorAll('text')){
   const value=norm(e.textContent),x=Number(e.getAttribute('x'));
   if(/^\d{1,2}\/\d{1,2}$/.test(value)&&Number.isFinite(x)&&x>0)calendar.push({label:value,x});
   const t=tip(e);if(t&&value)drugs.set(t.index,{name:value,product:t.text});
  }
  calendar.sort((a,b)=>a.x-b.x);
  const interval=calendar.length>1?calendar[1].x-calendar[0].x:0;
  const axisOK=interval>0&&calendar.every((v,i)=>i===0||Math.abs(v.x-calendar[i-1].x-interval)<Math.max(0.1,interval*0.01));
  const dayAt=x=>{
   if(!axisOK||!Number.isFinite(x)||x<calendar[0].x-0.002||x>=calendar.at(-1).x+interval+0.002)return '';
   const index=Math.min(calendar.length-1,Math.floor((x-calendar[0].x+0.001)/interval));
   return calendar[Math.max(0,index)]?.label||'';
  };
  let unknown=0,unknownDay=0;
  for(const e of svg.querySelectorAll('line[onmousemove],path[onmousemove]')){
   const t=tip(e);if(!t||!drugs.has(t.index)){unknown++;continue;}
   const d=drugs.get(t.index);
   if(e.tagName.toLowerCase()==='line'){
    const start=dayAt(Number(e.getAttribute('x1'))),end=dayAt(Number(e.getAttribute('x2')));
    if(!start||!end)unknownDay++;
    meds.push({kind:'prescription',drug:d.name,product:d.product,from:start,to:end,detail:t.text});
   }else{
    const m=(e.getAttribute('d')||'').match(/^\s*M\s*(-?\d+(?:\.\d+)?)\s*[, ]/i),day=dayAt(m?Number(m[1]):NaN);
    if(!day)unknownDay++;
    meds.push({kind:'MAR',drug:d.name,product:d.product,day,detail:t.text});
   }
  }
  if(unknown)warnings.push('有 '+unknown+' 個處方／給藥圖表標記未能配對，請核對。');
  if(unknownDay)warnings.push('有 '+unknownDay+' 個圖表標記無法核對日期，保留原始註記。');
  if(!drugs.size)warnings.push('處方圖表未辨識到藥物名稱，不代表沒有用藥。');
 }else warnings.push('找不到處方 SVG 圖表。');
 for(const [k,v] of Object.entries(status.states))if(v!==true)warnings.push('藥物／給藥類別 '+k+' 未確認勾選。');
 if(!status.shown)warnings.push('未確認顯示處方。');
 const result={ok:true,records,io:ioLines,meds,calendar:calendar.map(d=>d.label),warnings:[...new Set(warnings)]};
 if(JSON.stringify(result).length>700000)return bad('vitals_size');
 return result;
}

function workspaceVitalsTarget(origin,request,expectedId=null,expectedMrn=null){
 const bad=code=>({ok:false,code});
 if(location.origin!==origin||document.title.trim()!=='Clinical AI Workspace')return bad('destination');
 const approval=document.getElementById('his-v05-approval');
 if(approval?.dataset.enabled!=='1')return bad('import_disabled');
 if(approval.dataset.progressVitals!=='1')return bad('vitals_workspace_version');
 const panel=document.getElementById('clinical-workspace-panel'),status=document.getElementById('his-progress-vitals-status');
 if(!panel||panel.hidden||getComputedStyle(panel).display==='none'||status?.dataset.request!==request)return bad('vitals_case');
 const values={};for(const li of document.getElementById('his-current-case')?.querySelectorAll('li')||[]){const l=li.querySelector('strong');if(l)values[l.textContent.trim()]=li.textContent.trim().slice(l.textContent.length).trim();}
 const caseId=values['Case ID:'],mrn=values['病歷號 MRN:'];
 if(!/^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i.test(caseId||'')||!/^\d{1,32}$/.test(mrn||'')||values['Status:']!=='Active'||(expectedId&&caseId!==expectedId)||(expectedMrn&&mrn!==expectedMrn))return bad('vitals_case');
 return {ok:true,caseId,mrn};
}

async function vitalsWorkflow(sender,request,c){
 const tabId=sender.tab.id,doc=sender.documentId;let guard=null;
 const touched=new Map();
 try{
  const p=await run(tabId,workspaceVitalsTarget,[c.workspace.origin,request],doc);
  if(!p?.result?.ok||p.documentId!==doc)return p?.result?.ok?bad('vitals_case'):p?.result||bad('vitals_case');
  const {mrn,caseId}=p.result;
  const ward=await findWardTab(c,tabId);if(!ward.ok)return ward;
  guard=await makeForegroundGuard([ward.tabId],tabId);
  const patient=await lookup(ward.tabId,mrn,c.his);if(!patient.ok)return patient;
  if(patient.patient?.mrn!==mrn)return bad('vitals_patient_mismatch');
  const latest=patient.dates?.[0];if(!latest)return bad('vitals_ward_date');
  const current=async()=>{const r=await run(tabId,workspaceVitalsTarget,[c.workspace.origin,request,caseId,mrn],doc);return r?.documentId===doc&&r?.result?.ok;};
  if(!await current())return bad('vitals_case');
  const sameOrigin=t=>{try{return t.id!==ward.tabId&&t.id!==tabId&&new URL(t.url).origin===c.his.origin;}catch{return false;}};
  const before=new Map(),prior=new Map();
  for(const t of (await chrome.tabs.query({})).filter(sameOrigin)){
   try{const r=await run(t.id,vitalPage,[c.his.origin,mrn,'',request,'arm-open'],null,'MAIN');if(r?.documentId){before.set(t.id,r.documentId);if(r.result?.ok){prior.set(t.id,r.documentId);touched.set(t.id,r.documentId);guard.track(t.id);}}}catch{}
  }
  const known=new Set((await chrome.tabs.query({})).map(t=>t.id));
  const opened=await run(ward.tabId,openVitalEntry,[c.his.origin,mrn,latest],patient.documentId,'MAIN');
  if(!opened?.result?.ok||opened.documentId!==patient.documentId)return opened?.result?.ok?bad('vitals_link'):opened?.result||bad('vitals_link');
  const admission=opened.result.admissionDate,args=(mode,choice='')=>[c.his.origin,mrn,admission,request,mode,choice];
  let target=null,last='vitals_window',deadline=Date.now()+25000;
  while(Date.now()<deadline&&!target){
   await wait(450);if(!await current())return bad('vitals_case');const hits=[];
   for(const t of (await chrome.tabs.query({})).filter(sameOrigin)){
    try{
     if(t.status!=='complete')continue;
     const r=await run(t.id,vitalPage,args('probe'),null,'MAIN');
     if(!r?.documentId||r.result?.code==='vitals_form')continue;
     const fresh=!known.has(t.id)||(before.has(t.id)&&before.get(t.id)!==r.documentId)||(prior.get(t.id)===r.documentId&&r.result?.changed);
     if(!fresh){if(r.result?.ok)last='vitals_stale';continue;}
     guard.track(t.id);await guard.restoreIfStolen(t.id);
     if(!r.result?.ok){last=r.result?.code||last;continue;}
     hits.push({id:t.id,doc:r.documentId,state:r.result});
    }catch{}
   }
   if(hits.length>1)return bad('vitals_ambiguous');if(hits.length===1)target=hits[0];
  }
  if(!target)return bad(last);
  const uiWarnings=[];
  // Each checkbox may post back. Reacquire document and verify identity after
  // each operation; skip already checked boxes, never rapid-fire the controls.
  const confirmed=(state,k)=>k==='prescriptions'?state.shown:k==='IO'?state.io:state.states?.[k];
  const action=async k=>{
   if(!await current())return bad('vitals_case');
   if(confirmed(target.state,k)===true)return {ok:true};
   if(confirmed(target.state,k)===null){uiWarnings.push(k+'：找不到已確認的控制項。');return {ok:true};}
   const beforeDoc=target.doc,r=await run(target.id,vitalPage,args('action',k),beforeDoc,'MAIN');
   if(!r?.result?.ok||r.documentId!==beforeDoc)return r?.result?.ok?bad('vitals_control'):r?.result||bad('vitals_control');
   touched.set(target.id,beforeDoc);
   const until=Date.now()+22000;let last='vitals_update';
   while(Date.now()<until){
    await wait(500);if(!await current())return bad('vitals_case');
    try{
     const t=await chrome.tabs.get(target.id);if(!sameOrigin(t))return bad('origin');if(t.status!=='complete')continue;
     const n=await run(target.id,vitalPage,args('probe'),null,'MAIN');
     if(!n?.documentId)continue;
     if(!n.result?.ok){last=n.result?.code||last;if(['vitals_patient_mismatch','vitals_stay_mismatch','restricted'].includes(last))return bad(last);continue;}
     if(!confirmed(n.result,k))continue;
     // I/O is a native client-side toggle; the checkbox itself verifies state.
     // Other controls post back; require a new doc or acknowledged update.
     if(k!=='IO'&&n.documentId===beforeDoc&&!n.result.changed)continue;
     target.doc=n.documentId;target.state=n.result;await guard.restoreIfStolen(target.id);return {ok:true};
    }catch{}
   }
   return bad(last);
  };
  for(const k of ['prescriptions','IO','Antibiotics','Anodyne','Hematological','Others','MAR']){
   const r=await action(k);if(!r.ok)return r;
  }
  // Drug postbacks can reset the client-only I/O checkbox; restore it once.
  if(target.state.io!==true){const r=await action('IO');if(!r.ok)return r;}
  // Allow nested SVG documents/client-side rendering to finish; require current case throughout.
  let result=null;
  for(let i=0;i<12;i++){
   await wait(500);if(!await current())return bad('vitals_case');
   const r=await run(target.id,vitalPage,args('read'),target.doc,'MAIN');
   if(!r?.result?.ok||r.documentId!==target.doc)return r?.result?.ok?bad('vitals_update'):r?.result||bad('vitals_access');
   result=r.result;if(result.records.length&&result.meds.length&&result.io.length)break;
  }
  if(!await current())return bad('vitals_case');
  return {...result,warnings:[...new Set([...uiWarnings,...result.warnings])]};
 }catch{return bad('vitals_access');}
 finally{for(const [id,documentId] of touched)try{await run(id,vitalPage,[c.his.origin,'','',request,'clear'],documentId,'MAIN');}catch{}guard?.dispose();}
}
