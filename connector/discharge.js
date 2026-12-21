// V0.8.7: independent, read-only progress-note retrieval for Discharge.
// The two Workspace fields are drafts, not a hospital discharge confirmation.
const PROGRESS_PATH='/WebApplication/InPatient/Ward/InsertProgressNoteContent.aspx';
function expectedProgressPath(site){
 return isLocal(site.origin)&&site.path.endsWith('/mock_his.html')?site.path.replace(/mock_his\.html$/,'mock_progress.html'):PROGRESS_PATH;
}

// Inject in the registered, freshly queried Ward document. Use only the normal
// top row link, never synthesize a Portal URL, copy a tab, or click a save action.
function openProgressEntry(origin,mrn,latestDate){
 const bad=code=>({ok:false,code});
 if(location.origin!==origin||!/^\d{1,32}$/.test(mrn))return bad('origin');
 const norm=s=>String(s??'').normalize('NFKC').trim().replace(/\s+/g,' ');
 const day=s=>{const m=norm(s).match(/^(\d{4})[/-](\d{1,2})[/-](\d{1,2})$/);if(!m)return '';const d=new Date(Date.UTC(+m[1],+m[2]-1,+m[3]));return d.getUTCFullYear()===+m[1]&&d.getUTCMonth()===+m[2]-1&&d.getUTCDate()===+m[3]?d.toISOString().slice(0,10):'';};
 const visible=e=>!!e?.getClientRects().length&&getComputedStyle(e).visibility==='visible'&&!e.closest('[hidden],[aria-hidden="true"]');
 const expected=day(latestDate);
 if(!expected)return bad('discharge_ward_date');
 const links=[...document.querySelectorAll('a[id^="NTUHWeb1_QueryInPatientPersonAccountControl1_DataGridAccountList_"][id$="_LinkProgressNote"]')].filter(a=>visible(a)&&norm(a.innerText)==='程');
 const bound=links.filter(a=>{const r=a.closest('tr');return r&&[...r.cells].some(c=>visible(c)&&norm(c.innerText)===mrn);});
 if(!bound.length)return bad('discharge_progress_link');
 const a=bound[0],row=a.closest('tr');
 if(![...row.cells].some(c=>visible(c)&&day(c.innerText)===expected))return bad('discharge_ward_date');
 if(bound.filter(x=>x.closest('tr')===row).length!==1)return bad('discharge_progress_link');
 if(/禁止查閱|限制查閱|無權限|未授權/.test(row.innerText))return bad('restricted');
 const href=a.getAttribute('href')||'';
 const post=href.match(/^javascript:\s*__doPostBack\('([A-Za-z0-9_$]+)',''\)\s*;?$/);
 if(!/^NTUHWeb1_QueryInPatientPersonAccountControl1_DataGridAccountList_ctl\d+_LinkProgressNote$/.test(a.id)||!post||post[1].replace(/\$/g,'_')!==a.id||typeof window.__doPostBack!=='function')return bad('discharge_postback');
 setTimeout(()=>{if(a.isConnected&&visible(a)&&a.closest('tr')===row&&[...row.cells].some(c=>norm(c.innerText)===mrn)&&[...row.cells].some(c=>day(c.innerText)===expected))a.click();},80);
 return {ok:true,admissionDate:expected};
}

// One self-contained injected function; verify the visible patient/admission header
// before reading the list or any note text, including after a note postback.
function progressNotePage(origin,path,mrn,admissionDate,mode,expected=null,today=''){
 const bad=code=>({ok:false,code});
 const norm=s=>String(s??'').normalize('NFKC').replace(/\r/g,'').trim();
 const visible=e=>!!e?.getClientRects().length&&getComputedStyle(e).visibility==='visible'&&!e.closest('[hidden],[aria-hidden="true"]');
 const date=(y,m,d)=>{if(!/^\d{4}$/.test(String(y))||!/^\d{1,2}$/.test(String(m))||!/^\d{1,2}$/.test(String(d)))return '';const v=new Date(Date.UTC(+y,+m-1,+d));return v.getUTCFullYear()===+y&&v.getUTCMonth()===+m-1&&v.getUTCDate()===+d?v.toISOString().slice(0,10):'';};
 if(location.origin!==origin||location.pathname!==path||!/^\d{1,32}$/.test(mrn))return bad('origin');
 if(document.readyState!=='complete')return bad('discharge_progress_loading');
 const lines=norm(document.body?.innerText).split('\n').slice(0,55);
 const head=lines.join(' ').replace(/\s+/g,' ');
 const re=/\([^()]*\)\s*(\d{1,32})\s*入(?:院(?:日(?:期)?)?)?\s*[:：]?\s*(\d{4})[/-](\d{1,2})[/-](\d{1,2})(?!\d)/g;
 if(lines.some(line=>/禁止查閱|限制查閱|無權限|未授權|權限不足/.test(line)))return bad('restricted');
 const headers=[...new Map([...head.matchAll(re)].map(m=>{const h={id:m[1],day:date(m[2],m[3],m[4])};return [h.id+'|'+h.day,h];})).values()];
 if(headers.length!==1)return bad('discharge_progress_header');
 if(headers[0].id!==mrn)return bad('discharge_patient_mismatch');
 if(!admissionDate||headers[0].day!==admissionDate)return bad('discharge_stay_mismatch');
 // Probe only needs to establish the fresh document's identity.
 if(mode==='probe')return {ok:true};
 const all=[...document.querySelectorAll('a[id^="NTUHWeb1_ucProgressNoteList_grvSOList_"][id$="_NoteName"]')].filter(visible);
 const candidates=all.filter(a=>/^(?:Progress\s+Note\b|Weekly(?:\s|[./…]|$))/i.test(norm(a.textContent)));
 if(!candidates.length)return bad('discharge_note_missing');
 const a=candidates[0],row=a.closest('tr'),title=norm(a.textContent);
 if(!row||!/^NTUHWeb1_ucProgressNoteList_grvSOList_ctrl\d+_NoteName$/.test(a.id))return bad('discharge_note_link');
 // The list displays MM-DD. Comparing it with the selected note guards against
 // reading a previous selection; the actual year comes only from the date inputs.
 const days=[...row.cells].map(c=>norm(c.innerText)).map(s=>s.match(/^(\d{1,2})[-/](\d{1,2})$/)).filter(Boolean);
 if(days.length!==1)return bad('discharge_note_list_date');
 const md=days[0][1].padStart(2,'0')+'-'+days[0][2].padStart(2,'0');
 const key={id:a.id,title,md};
 if(expected&&(expected.id!==key.id||expected.title!==key.title||expected.md!==key.md))return bad('discharge_note_changed');
 const get=id=>{const nodes=document.querySelectorAll('[id="'+id+'"]');return nodes.length===1?nodes[0]:null;};
 const prefix='NTUHWeb1_BlankNoteMainTab_';
 const fields=['YearInput','MonthInput','DayInput'].map(x=>get(prefix+'ucInsertDateTime_'+x));
 const validFields=fields.every(e=>e?.tagName==='INPUT'&&e.type==='text'&&e.readOnly&&visible(e));
 const note=get(prefix+'txbBlankContnt');
 const validNote=note?.tagName==='TEXTAREA'&&visible(note);
 const selectedDate=validFields?date(...fields.map(e=>norm(e.value))):'';
 const text=validNote?note.value:'';
 // Fingerprint of existing view is transient and only used to reject a stale
 // partial postback; never return its text on the select operation.
 const fingerprint=()=>{let hash=2166136261;for(let i=0;i<text.length;i++)hash=Math.imul(hash^text.charCodeAt(i),16777619);return selectedDate+'|'+text.length+'|'+(hash>>>0);};
 if(mode==='select'){
  const href=a.getAttribute('href')||'',post=href.match(/^javascript:\s*__doPostBack\('([A-Za-z0-9_$]+)',''\)\s*;?$/);
  if(!post||post[1].replace(/\$/g,'_')!==a.id||typeof window.__doPostBack!=='function')return bad('discharge_postback');
  // Native click preserves SwitchNote('blank',this) and normal ASP.NET postback.
  setTimeout(()=>{if(a.isConnected&&visible(a)&&norm(a.textContent)===title&&a.closest('tr')===row)a.click();},80);
  return {ok:true,key,before:fingerprint()};
 }
 if(mode!=='read')return bad('discharge_note_link');
 if(!validFields||!validNote||!selectedDate||!text.trim())return bad('discharge_note_not_ready');
 if(selectedDate.slice(5)!==md||selectedDate<admissionDate||!today||selectedDate>today)return bad('discharge_note_date');
 if(text.length>400000)return bad('discharge_note_size');
 return {ok:true,date:selectedDate.replaceAll('-','/'),text,fingerprint:fingerprint()};
}

// The request originates from a genuine click in the registered Workspace.
// Read and fill only the exact two fields, never the weekly summary, generated
// output or any Portal record. The same Case, document and request must survive.
function workspaceDischargeTarget(origin,request,expectedId=null,expectedMrn=null,payload=null,mode='probe'){
 const bad=code=>({ok:false,code});
 if(location.origin!==origin||document.title.trim()!=='Clinical AI Workspace')return bad('destination');
 const approve=document.getElementById('his-v05-approval');
 if(approve?.dataset.enabled!=='1')return bad('import_disabled');
 if(approve.dataset.discharge!=='1')return bad('discharge_workspace_version');
 const panel=document.getElementById('clinical-workspace-panel'),status=document.getElementById('his-discharge-client-status');
 if(!panel||panel.hidden||getComputedStyle(panel).display==='none'||!status||status.dataset.request!==request)return bad('discharge_case');
 const summary=document.getElementById('his-current-case'),values={};
 for(const li of summary?.querySelectorAll('li')||[]){const label=li.querySelector('strong');if(label)values[label.textContent.trim()]=li.textContent.trim().slice(label.textContent.length).trim();}
 const caseId=values['Case ID:'],mrn=values['病歷號 MRN:'];
 if(!/^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i.test(caseId||'')||!/^\d{1,32}$/.test(mrn||'')||values['Status:']!=='Active'||(expectedId&&caseId!==expectedId)||(expectedMrn&&mrn!==expectedMrn))return bad('discharge_case');
 const field=id=>{const root=document.getElementById(id);if(!root)return null;const all=[...(root.matches('textarea,input[type=text]')?[root]:[]),...root.querySelectorAll('textarea,input[type=text]')];return all.length===1&&!all[0].readOnly&&!all[0].disabled?all[0]:null;};
 const events=field('his-discharge-events'),dateBox=field('his-discharge-date');
 if(!events||!dateBox)return bad('discharge_fields');
 if(mode==='probe')return {ok:true,caseId,mrn};
 if(mode!=='apply'||!payload||typeof payload.text!=='string'||!payload.text.trim()||payload.text.length>400000||!/^\d{4}\/\d{2}\/\d{2}$/.test(payload.date))return bad('discharge_note_not_ready');
 // No partial overwrite: if either existing value differs, leave both alone.
 if((events.value.trim()&&events.value!==payload.text)||(dateBox.value.trim()&&dateBox.value!==payload.date))return bad('discharge_existing');
 const set=(el,value)=>{const proto=el instanceof HTMLTextAreaElement?HTMLTextAreaElement.prototype:HTMLInputElement.prototype;Object.getOwnPropertyDescriptor(proto,'value').set.call(el,value);};
 const changed=[];const original=[events.value,dateBox.value];
 try{
  for(const [el,value] of [[events,payload.text],[dateBox,payload.date]])if(el.value!==value){set(el,value);changed.push(el);}
  // Both values are staged synchronously before emitting the input events.
  if(events.value!==payload.text||dateBox.value!==payload.date)throw Error('verify');
  for(const el of changed){el.dispatchEvent(new Event('input',{bubbles:true,composed:true}));el.dispatchEvent(new Event('change',{bubbles:true,composed:true}));}
  if(events.value!==payload.text||dateBox.value!==payload.date)throw Error('verify');
  if(changed.length){status.dataset.filled=request;document.dispatchEvent(new CustomEvent('clinical-discharge-filled',{detail:caseId}));}
  return {ok:true,date:payload.date,changed:changed.length>0};
 }catch{
  // No hospital write or server save was attempted. Roll back our own values.
  for(const [i,el] of [events,dateBox].entries())if(changed.includes(el)&&el.isConnected&&el.value===[payload.text,payload.date][i])try{set(el,original[i]);el.dispatchEvent(new Event('input',{bubbles:true,composed:true}));el.dispatchEvent(new Event('change',{bubbles:true,composed:true}));}catch{}
  return bad('discharge_fill_verify');
 }
}

function progressTabMatches(tab,site,path){try{const u=new URL(tab.url);return u.origin===site.origin&&u.pathname===path;}catch{return false;}}
// Observe a reused window even when Edge retains the opener of an earlier
// ward tab. A changed document or a replaced/updated progress-list DOM is
// required; an unchanged existing page is never treated as a fresh list.
function progressRefreshEvidence(origin,path,token,mode){
 if(location.origin!==origin||location.pathname!==path)return {ok:false};
 const key='__clinicalProgress087';
 if(mode==='clear'){if(globalThis[key]?.token===token)delete globalThis[key];return {ok:true};}
 const anchors=[...document.querySelectorAll('a[id^="NTUHWeb1_ucProgressNoteList_grvSOList_"][id$="_NoteName"]')];
 const signature=anchors.map(a=>[a.id,a.textContent,a.closest('tr')?.innerText].join('|')).join('\n');
 if(mode==='arm'){globalThis[key]={token,first:anchors[0]||null,signature};return {ok:true};}
 const prior=globalThis[key];
 return {ok:true,changed:!!prior&&prior.token===token&&anchors.length>0&&(prior.first!==anchors[0]||prior.signature!==signature)};
}
async function snapshotProgressTabs(tabs,wardId,site,path,token){
 const prior=new Map();
 for(const t of tabs){
  if(t.id===wardId||!progressTabMatches(t,site,path))continue;
  try{const r=await run(t.id,progressRefreshEvidence,[site.origin,path,token,'arm']);if(r?.documentId&&r.result?.ok)prior.set(t.id,r.documentId);}catch{}
 }
 return prior;
}
async function findProgressWindow(wardId,site,path,before,prior,mrn,admissionDate,guard,token){
 const deadline=Date.now()+26000;let last='discharge_progress_window';
 while(Date.now()<deadline){
  await wait(350);const found=[];let sawPath=false,sawStale=false,sawDenied=false;const diagnostics=[];
  for(const t of await chrome.tabs.query({})){
   if(t.id===wardId||!progressTabMatches(t,site,path))continue;
   sawPath=true;
   // The exact origin/path confines the search. openerTabId is not a patient
   // identity signal (Edge can retain a stale or different opener on reuse).
   if(t.status==='loading')continue;
   const old=before.has(t.id),oldTab=before.get(t.id),oldDoc=prior.get(t.id);
   const changedPath=old&&oldTab&&typeof oldTab.url==='string'&&!progressTabMatches(oldTab,site,path);
   if(old&&!oldDoc&&!changedPath){sawStale=true;continue;}
   try{
    const r=await run(t.id,progressNotePage,[site.origin,path,mrn,admissionDate,'probe']);
    if(!r?.documentId){sawDenied=true;continue;}
    if(old&&r.documentId===oldDoc){
      const evidence=await run(t.id,progressRefreshEvidence,[site.origin,path,token,'check'],r.documentId);
      if(evidence?.documentId!==r.documentId||!evidence.result?.changed){sawStale=true;continue;}
    }
    guard.track(t.id);await guard.restoreIfStolen(t.id);
    if(r.result?.ok)found.push({tabId:t.id,documentId:r.documentId});
    else if(r.result?.code)diagnostics.push(r.result.code);
   }catch{sawDenied=true;}
  }
  if(found.length>1)return bad('discharge_progress_ambiguous');
  if(found.length===1)return {ok:true,...found[0]};
  if(diagnostics.some(x=>x==='restricted'))return bad('restricted');
  // When there are several unrelated progress tabs, allow time for the
  // native target to finish navigating; never read a mismatched record.
  last=diagnostics.find(x=>['discharge_patient_mismatch','discharge_stay_mismatch'].includes(x))||diagnostics[0]||
       (sawStale?'discharge_progress_stale':sawDenied?'discharge_progress_access':sawPath?'discharge_progress_loading':'discharge_progress_window');
 }
 return bad(last);
}
async function readSelectedProgress(target,site,path,mrn,admissionDate,selected,today){
 const deadline=Date.now()+18000;let last='discharge_note_not_ready',previous=null;
 while(Date.now()<deadline){
  await wait(350);
  try{
   const tab=await chrome.tabs.get(target.tabId);if(!progressTabMatches(tab,site,path))return bad('origin');if(tab.status==='loading')continue;
   const r=await run(target.tabId,progressNotePage,[site.origin,path,mrn,admissionDate,'read',selected.key,today]);
   if(!r?.documentId)continue;
   if(!r.result?.ok){last=r.result?.code||last;if(['restricted','discharge_patient_mismatch','discharge_stay_mismatch','discharge_note_changed','origin','discharge_note_size'].includes(last))return bad(last);previous=null;continue;}
   // Full navigation, or a partial update whose actual date/content changed.
   if(r.documentId===target.documentId&&r.result.fingerprint===selected.before){last='discharge_note_stale';previous=null;continue;}
   if(previous?.doc===r.documentId&&previous.date===r.result.date&&previous.text===r.result.text)return r.result;
   previous={doc:r.documentId,date:r.result.date,text:r.result.text};
  }catch{previous=null;}
 }
 return bad(last);
}
async function dischargeWorkflow(sender,request,c){
 const tabId=sender.tab.id,doc=sender.documentId;
 let guard=null,priorTabs=null,progressPath=null;
 try{
  const p=await run(tabId,workspaceDischargeTarget,[c.workspace.origin,request],doc);
  if(!p?.result?.ok||p.documentId!==doc)return p?.result?.ok?bad('discharge_case'):p?.result||bad('discharge_case');
  const {mrn,caseId}=p.result;
  const ward=await findWardTab(c,tabId);if(!ward.ok)return ward;
  guard=await makeForegroundGuard([ward.tabId],tabId);
  const patient=await lookup(ward.tabId,mrn,c.his);
  if(!patient.ok)return patient;
  if(patient.patient?.mrn!==mrn)return bad('discharge_patient_mismatch');
  const latest=patient.dates?.[0];if(!latest)return bad('discharge_ward_date');
  const current=await run(tabId,workspaceDischargeTarget,[c.workspace.origin,request,caseId,mrn],doc);
  if(!current?.result?.ok||current.documentId!==doc)return bad('discharge_case');
  const path=expectedProgressPath(c.his),tabs=await chrome.tabs.query({}),before=new Map(tabs.map(t=>[t.id,t])),prior=await snapshotProgressTabs(tabs,ward.tabId,c.his,path,request);
  priorTabs=prior;progressPath=path;for(const id of prior.keys())guard.track(id);
  const open=await run(ward.tabId,openProgressEntry,[c.his.origin,mrn,latest],patient.documentId,'MAIN');
  if(!open?.result?.ok||open.documentId!==patient.documentId)return open?.result?.ok?bad('discharge_progress_link'):open?.result||bad('discharge_progress_link');
  const admissionDate=open.result.admissionDate;
  const target=await findProgressWindow(ward.tabId,c.his,path,before,prior,mrn,admissionDate,guard,request);if(!target.ok)return target;
  const select=await run(target.tabId,progressNotePage,[c.his.origin,path,mrn,admissionDate,'select'],target.documentId,'MAIN');
  if(!select?.result?.ok||select.documentId!==target.documentId)return select?.result?.ok?bad('discharge_note_changed'):select?.result||bad('discharge_note_missing');
  const today=retrievalBounds080(RETRIEVAL_DEFAULTS080).today;
  const note=await readSelectedProgress(target,c.his,path,mrn,admissionDate,select.result,today);
  if(!note.ok)return note;
  await guard.restoreIfStolen(target.tabId);
  if(!matches(await chrome.tabs.get(tabId),c.workspace))return bad('destination');
  const fill=await run(tabId,workspaceDischargeTarget,[c.workspace.origin,request,caseId,mrn,{date:note.date,text:note.text},'apply'],doc);
  if(!fill?.result?.ok||fill.documentId!==doc)return fill?.result?.ok?bad('discharge_case'):fill?.result||bad('discharge_fill_verify');
  return {ok:true,date:fill.result.date,changed:fill.result.changed};
 }catch{return bad('discharge_access');}finally{
  if(priorTabs&&progressPath)for(const [id,oldDoc] of priorTabs)try{await run(id,progressRefreshEvidence,[c.his.origin,progressPath,request,'clear'],oldDoc);}catch{}
  guard?.dispose();
 }
}
