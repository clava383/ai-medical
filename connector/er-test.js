/* Independent, local-only ER consult diagnostic. No duplication, timeline,
 * Workspace import, URL reconstruction, or credential handling. */
const erTests=new Map();
const knownConsultTabs=new Map(); // only tab ID, document ID and approved origin/path, no patient content
const CONSULT_WINDOW_KEY='clinicalConsultWindow0716';
async function rememberConsultWindow(id,origin,path,doc){
 const value={id,origin,path,doc};knownConsultTabs.clear();knownConsultTabs.set(id,value);
 // Session-only metadata survives MV3 worker suspension, never stores a report,
 // MRN, query string, credentials or URL parameters.
 try{await chrome.storage?.session?.set({[CONSULT_WINDOW_KEY]:value});}catch{}
}
async function restoreConsultWindow(){
 try{const saved=(await chrome.storage?.session?.get(CONSULT_WINDOW_KEY))?.[CONSULT_WINDOW_KEY];if(saved&&Number.isInteger(saved.id)&&typeof saved.doc==='string'&&typeof saved.path==='string'&&[ER_PORTAL,ER_ORIGIN].includes(saved.origin))knownConsultTabs.set(saved.id,saved);}catch{}
}
function erConsultWindowProbe(origin){
 if(location.origin!==origin)return false;
 return [...document.querySelectorAll('a[id]')].some(a=>/^NTUHWeb1_NotifyDrRecord_ctl\d+_SelectButton$/.test(a.id)&&a.getClientRects().length>0&&String(a.innerText||'').trim()==='查詢');
}
async function snapshotConsultWindows(tabs,workId){
 const prior=new Map();await restoreConsultWindow();
 for(const t of tabs){
  if(t.id===workId||t.status!=='complete')continue;
  try{const u=new URL(t.url);if(![ER_PORTAL,ER_ORIGIN].includes(u.origin)||erStartKind(u))continue;
   const r=await run(t.id,erConsultWindowProbe,[u.origin]);if(r?.documentId&&r.result===true)prior.set(t.id,{doc:r.documentId,origin:u.origin,path:u.pathname});
  }catch{}
 }return prior;
}

const ER_PORTAL='https://ihisaw.ntuh.gov.tw'; // Ward work, not the portal homepage.
const ER_HOME='https://portal.ntuh.gov.tw';
const ER_WARD_PATH='/WebApplication/InPatient/Ward/OpenWard.aspx';
const ER_HOME_PATH='/General/NewRedirect.aspx';
function erStartKind(u){
 if(u.origin===ER_PORTAL&&u.pathname===ER_WARD_PATH)return 'ward';
 if(u.origin===ER_HOME&&u.pathname===ER_HOME_PATH)return 'home';
 if(u.origin===ER_ORIGIN&&u.pathname===ER_ENTRY)return 'er';
 return '';
}
// Route only the bound main tab, a fresh native destination, or a destination
// whose previous document was snapshotted before the native action.
// Timeline and consult windows are never route candidates. Do not copy URLs.
async function routePortalMain(sourceId,target,options={}){
 const owned=options.background&&!options.foreground&&typeof makeForegroundGuard==='function'?await makeForegroundGuard([sourceId]):null;
 try{return await routePortalMainInternal(sourceId,target,{...options,foreground:options.foreground||owned});}finally{owned?.dispose();}
}
async function routePortalMainInternal(sourceId,target,{check=()=>{},mark=()=>{},sourceDocumentId=null,background=false,foreground=null}={}){
 const fail=code=>{throw Error(code);};
 const url=async id=>{const t=await chrome.tabs.get(id);return new URL(t.url);};
 const probe=async id=>{const p=await run(id,timelineDocumentProbe,[]);if(!p?.documentId||p.result!==true)fail('er_consult_navigation');return p.documentId;};
 const call=async(id,mode,origin,doc)=>{check();const r=await run(id,erConsultDOM,[mode,origin,'','','',{}],doc,'MAIN');if(r?.documentId!==doc||!r.result?.ok)fail(r?.result?.code||'er_consult_controls');return r;};
 const focus=async id=>{check();if(!background&&!await activateTab(id))fail('er_consult_focus_main');};
 const move=async(id,doc,mode,origin,wanted,missing)=>{
  const tabs=await chrome.tabs.query({}),before=new Set(tabs.map(t=>t.id)),prior=new Map();
  for(const t of tabs){if(t.id===id)continue;try{
   if(erStartKind(new URL(t.url))===wanted)prior.set(t.id,await probe(t.id));
  }catch{}}
  await call(id,mode,origin,doc);
  const end=Date.now()+22000;
  while(Date.now()<end){check();await wait(350);const found=[];
   for(const t of await chrome.tabs.query({})){
    if(t.status!=='complete'||(t.id!==id&&before.has(t.id)&&!prior.has(t.id)))continue;
    try{if(erStartKind(new URL(t.url))!==wanted)continue;const d=await probe(t.id);if((t.id===id&&d===doc)||prior.get(t.id)===d)continue;found.push({id:t.id,doc:d});}catch{}
   }
   if(found.length>1)fail('er_consult_home_ambiguous');if(found.length===1){await focus(found[0].id);if(background)await foreground?.restoreIfStolen(found[0].id);return found[0];}
  }fail(missing);
 };
 let kind=erStartKind(await url(sourceId));if(!kind||!['ward','er'].includes(target))fail('er_test_start_page');
 const origins=[...new Set([kind==='ward'?ER_PORTAL:kind==='home'?ER_HOME:ER_ORIGIN,...(kind===target?[]:[ER_HOME,target==='ward'?ER_PORTAL:ER_ORIGIN])])];
 if(!await chrome.permissions.contains({origins:origins.map(o=>o+'/*')}))fail('er_consult_permission');
 await focus(sourceId);let work={id:sourceId,doc:await probe(sourceId)};
 if(sourceDocumentId&&work.doc!==sourceDocumentId)fail('er_consult_source_changed');
 if(erStartKind(await url(work.id))!==kind)fail('er_consult_source_changed');
 if(kind===target)return work;
 if(kind!=='home'){
  mark('wardHome',kind==='ward'?'主頁：病房作業 → Portal 首頁':'主頁：急診醫療 → Portal 首頁');
  work=await move(work.id,work.doc,kind==='ward'?'home':'erHome',kind==='ward'?ER_PORTAL:ER_ORIGIN,'home','er_test_home_window');
 }
 const ward=target==='ward';
 const menuStep=async mode=>{const end=Date.now()+20000;let last='er_consult_menu_entry';while(Date.now()<end){check();await wait(350);if(erStartKind(await url(work.id))!=='home'||await probe(work.id)!==work.doc)fail('er_consult_source_changed');try{return await call(work.id,mode,ER_HOME,work.doc);}catch(e){last=e.message;if(!['er_consult_menu_emergency','er_consult_menu_entry'].includes(last))throw e;}}fail(last);};
 mark('menuMedical','Portal 首頁：醫療系統');await menuStep(ward?'wardMenuMedical':'menuMedical');
 mark('menuEmergency',ward?'醫療系統：診間病房':'醫療系統：急診系統');await menuStep(ward?'wardMenuSub':'menuEmergency');
 mark('menuEntry',ward?'診間病房：病房作業':'急診系統：急診醫療');
 // Entry navigation can occur in the same main tab or a newly associated tab.
 work=await move(work.id,work.doc,ward?'wardMenuEntry':'menuEntry',ER_HOME,target,ward?'er_consult_return_ward':'er_consult_entry_navigation');
 return work;
}
async function runERStandalone(job,sourceId,mrn,previewId,expected=null){
 const trace=job.trace,check=()=>{if(job.cancelled)throw Error('er_consult_cancelled');};
 let date='',time='',step='start',workId=sourceId;
 const mark=(key,label)=>{step=key;job.stage=label;trace.push(label);if(expected?.onStage)expected.onStage(label);};
 const call=async(id,mode,origin,doc,extra={})=>{check();const r=await run(id,erConsultDOM,[mode,origin,mrn,date,time,extra],doc,'MAIN');if(!r?.documentId||(doc&&r.documentId!==doc)||!r.result?.ok)throw Error(r?.result?.code||'er_consult_controls');return r;};
 const probe=async id=>{const p=await run(id,timelineDocumentProbe,[]);if(!p?.documentId||p.result!==true)throw Error('er_consult_navigation');return p.documentId;};
 const updated=async(id,oldDoc,mode)=>{
  const end=Date.now()+18000;let last='er_consult_navigation';
  while(Date.now()<end){check();await wait(350);try{
   const t=await chrome.tabs.get(id);if(t.status!=='complete')continue;const u=new URL(t.url);if(erStartKind(u)!=='er')throw Error('er_consult_origin');
   const d=await probe(id);return await call(id,mode,ER_ORIGIN,d,{sameDocument:d===oldDoc});
  }catch(e){last=e.message;if(['er_consult_origin','er_consult_patient','er_consult_restricted','er_consult_cancelled'].includes(last))throw e;}}
  throw Error(/^er_consult_[a-z_]+$/.test(last)?last:'er_consult_navigation');
 };

 try{
  mark('permission','1. 檢查急診網站權限及目前分頁');
  const route=await routePortalMain(sourceId,'er',{check,mark,sourceDocumentId:expected?.sourceDocumentId,background:!!expected?.background,foreground:expected?.foreground});
  workId=route.id;job.mainTabId=workId;
  mark('search','3. 急診醫療頁面：輸入病歷號及查詢');
  const search=await call(workId,'search',ER_ORIGIN,route.doc,{trackStandalone:true});
  mark('patient','4a. 等待查詢結果更新，點擊左側最新一列姓名');
  const patient=await updated(workId,search.documentId,'testPatient');
  mark('verifyPatient','4b. 等待病人資料載入，核對上方病歷號及檢傷時間');
  const verified=await updated(workId,patient.documentId,'testVisit');
  date=verified.result.date;time=verified.result.time||'';
  if(!/^\d{4}-\d{2}-\d{2}$/.test(date||''))throw Error('er_consult_visit_date');
  if(expected&&!matchesExpectedERVisit(expected,date,time))throw Error('er_consult_visit_mismatch');
  job.date=date;job.time=time;
  const tabsBefore=await chrome.tabs.query({}),before=new Set(tabsBefore.map(t=>t.id)),priorConsult=await snapshotConsultWindows(tabsBefore,workId);
  for(const id of priorConsult.keys())expected?.foreground?.track(id);
  mark('consult','5. 點擊本次急診的「會診」');
  const opened=await call(workId,'testConsult',ER_ORIGIN,verified.documentId);
  mark('window','6. 等待可確認的會診視窗與清單');
  let target=null,staleConsult=false;const end=Date.now()+20000;
  while(Date.now()<end){check();await wait(400);const found=[];
   for(const t of await chrome.tabs.query({})){
    if(t.status!=='complete'||(t.id!==workId&&before.has(t.id)&&!priorConsult.has(t.id)))continue;
    try{const v=new URL(t.url);if(![ER_PORTAL,ER_ORIGIN].includes(v.origin)||erStartKind(v))continue;const old=priorConsult.get(t.id);if(old&&(v.origin!==old.origin||v.pathname!==old.path))continue;const d=await probe(t.id);if(t.id===workId&&d===opened.documentId)continue;if(old&&d===old.doc){staleConsult=true;continue;}
     // Probe the exact consultation-list DOM before running list validation.
     // Other hospital tabs (including TimeLine and Progress) cannot match it.
     const shape=await run(t.id,erConsultWindowProbe,[v.origin],d);if(shape?.documentId!==d||shape.result!==true)continue;
     const r=await run(t.id,erConsultDOM,['list',v.origin,mrn,date,time,{}],d,'MAIN');if(r?.result?.ok&&r.documentId===d)found.push({id:t.id,origin:v.origin,doc:d,list:r.result.ids,signature:r.result.signature});else if(['er_consult_patient','er_consult_restricted'].includes(r?.result?.code))throw Error(r.result.code);
    }catch(e){if(['er_consult_patient','er_consult_restricted'].includes(e.message))throw e;}
   }
   if(found.length>1)throw Error('er_consult_ambiguous');if(found.length===1){target=found[0];break;}
  }
  if(!target)throw Error(staleConsult?'er_consult_window_stale':'er_consult_window');if(!expected?.background&&!await activateTab(target.id))throw Error('er_consult_navigation');if(expected?.background)await expected.foreground?.restoreIfStolen(target.id);
  let reportDoc=target.doc;const entries=[];
  for(const id of target.list){
   mark('select',`7. 點擊照會查詢 ${entries.length+1} / ${target.list.length}`);
   const extra={ids:target.list,id,signature:target.signature};await call(target.id,'select',target.origin,reportDoc,extra);
   mark('read',`8. 擷取照會科部／時間及五欄內容 ${entries.length+1} / ${target.list.length}`);
   const deadline=Date.now()+18000;let read=null,last='er_consult_navigation';
   while(Date.now()<deadline){check();await wait(350);try{const t=await chrome.tabs.get(target.id);if(t.status!=='complete')continue;if(new URL(t.url).origin!==target.origin)throw Error('er_consult_origin');const d=await probe(target.id);if(d===reportDoc)continue;read=await call(target.id,'read',target.origin,d,extra);break;}catch(e){last=e.message;if(['er_consult_origin','er_consult_patient','er_consult_restricted','er_consult_list_changed','er_consult_cancelled'].includes(last))throw e;}}
   if(!read)throw Error(/^er_consult_[a-z_]+$/.test(last)?last:'er_consult_navigation');reportDoc=read.documentId;const report=erConsultEntry(read.result);if(entries.some(e=>erConsultSame(e,report)))throw Error('er_consult_stale');entries.push(report);
  }
  check();try{const targetURL=new URL((await chrome.tabs.get(target.id)).url);if(targetURL.origin===target.origin&&!erStartKind(targetURL)&&await probe(target.id)===reportDoc)await rememberConsultWindow(target.id,targetURL.origin,targetURL.pathname,reportDoc);}catch{}check();job.entries=entries;job.status='done';mark('done','完成：照會科部、照會時間、回覆時間及五欄內容（本機預覽）');
 }catch(e){if(!job.cancelled){job.status='failed';job.code=/^er_(?:consult|test)_[a-z_]+$/.test(e.message)?e.message:'er_consult_navigation';job.failedStep=step;job.entries=[];}}
 finally{if(!expected?.background&&!job.cancelled)try{await activateTab(previewId);}catch{}}
}
async function startERTest(msg){
 if(timelineBusy||[...previews.values()].some(j=>j.importing)||[...jobs.values()].some(j=>j.status==='running'))return bad('busy');
 const mrn=String(msg.mrn||'').normalize('NFKC').trim();if(!/^\d{1,32}$/.test(mrn)||!Number.isInteger(msg.tabId))return bad('invalid');
 timelineBusy=true;
 try{
  const tab=await chrome.tabs.get(msg.tabId);const u=new URL(tab.url);if(!tab.active||!erStartKind(u))return bad('er_test_start_page');
  // Discard previous standalone previews before starting another patient.
  for(const j of erTests.values()){j.cancelled=true;j.entries=[];}erTests.clear();
  const p=await chrome.tabs.create({url:chrome.runtime.getURL('er-test.html'),active:false});
  const job={status:'running',stage:'準備開始',trace:[],entries:[],cancelled:false};erTests.set(p.id,job);
  void runERStandalone(job,tab.id,mrn,p.id).finally(()=>{timelineBusy=false;});return {ok:true};
 }finally{if(![...erTests.values()].some(j=>j.status==='running'&&!j.cancelled))timelineBusy=false;}
}
function erTestReply(msg,sender){
 if(sender.url!==chrome.runtime.getURL('er-test.html')||sender.frameId!==0||!sender.tab)return bad('access');
 const j=erTests.get(sender.tab.id);if(!j)return bad('er_test_expired');
 if(msg.type==='er-test:clear'){j.cancelled=true;j.entries=[];erTests.delete(sender.tab.id);return {ok:true};}
 return {ok:true,status:j.status,stage:j.stage,trace:j.trace,date:j.date,time:j.time,code:j.code,failedStep:j.failedStep,entries:j.status==='done'?j.entries:[]};
}
chrome.tabs.onRemoved.addListener(id=>{if(knownConsultTabs.delete(id))void (async()=>{try{const saved=(await chrome.storage?.session?.get(CONSULT_WINDOW_KEY))?.[CONSULT_WINDOW_KEY];if(saved?.id===id)await chrome.storage?.session?.remove(CONSULT_WINDOW_KEY);}catch{}})();const j=erTests.get(id);if(j){j.cancelled=true;j.entries=[];erTests.delete(id);}});

// In integrated mode, the header exposes triage time, not necessarily arrival.
// Match the actual timeline triage timestamp at minute precision; if absent,
// a date-only match is allowed only for one unambiguous same-day visit.
function matchesExpectedERVisit(plan,date,time){
 if(plan.triageDate&&plan.triageTime)return date===plan.triageDate&&/^\d{2}:\d{2}/.test(time||'')&&time.slice(0,5)===plan.triageTime.slice(0,5);
 return !plan.requireTime&&date===plan.date;
}
async function collectIntegratedERConsult(parent,ticket,site,plan,previewId,foreground=null){
 const fail=(code,step='start')=>({status:'failed',date:plan.date,code,step,entries:[]});
 if(parent.cancelled)return fail('er_consult_cancelled');
 if(plan.status!=='candidate')return fail('er_consult_incomplete');
 if(site.origin!==ER_PORTAL||site.path!==ER_WARD_PATH)return fail('er_test_start_page');
 if(plan.requireTime&&(!plan.triageDate||!plan.triageTime))return fail('er_consult_visit_time');
 let step='source';
 try{
  parent.stage='最新急診照會｜切回原病房作業主分頁';
  const tab=await chrome.tabs.get(ticket.hisTabId),kind=erStartKind(new URL(tab.url));
  if(!kind)return fail('er_consult_source_changed',step);
  // The original main tab was bound to this patient before timeline reading.
  // If it is still ward, verify the current document again (the native timeline
  // postback can reload it). If it is now
  // home/ER, re-query the patient and verify the actual visit before consult.
  let sourceDocumentId;
  if(kind==='ward'){
   const verified=await run(ticket.hisTabId,extractPatient,[ticket.mrn]);
   if(!verified?.documentId||!verified.result?.ok||verified.result.patient.mrn!==ticket.mrn)return fail('er_consult_source_changed',step);
   sourceDocumentId=verified.documentId;
  }
  const sub={status:'running',trace:[],entries:[],get cancelled(){return parent.cancelled;}};
  await runERStandalone(sub,ticket.hisTabId,ticket.mrn,previewId,{...plan,sourceDocumentId,background:true,foreground,onStage:s=>{parent.stage='最新急診照會｜'+s;}});
  if(parent.cancelled)return fail('er_consult_cancelled');
  if(sub.status!=='done')return {...fail(sub.code||'er_consult_navigation',sub.failedStep||'start'),trace:sub.trace};
  const result={status:'done',date:plan.date,time:plan.time||'',triageDate:sub.date,triageTime:sub.time,entries:sub.entries,trace:sub.trace};
  // If native navigation opened a separate window, preserve the original ward.
  // Otherwise restore only the verified main tab, never the consult window.
  step='returnWard';
  try{
   const original=await chrome.tabs.get(ticket.hisTabId);
   if(erStartKind(new URL(original.url))==='ward')result.returnWard='already';
   else{
    await routePortalMain(sub.mainTabId,'ward',{background:true,foreground,check:()=>{if(parent.cancelled)throw Error('er_consult_cancelled');},mark:(key,label)=>{parent.stage='照會完成｜'+label;result.trace.push(label);}});
    result.returnWard='done';
   }
  }catch(e){result.returnWard='failed';result.returnCode=/^er_(?:consult|test)_[a-z_]+$/.test(e.message)?e.message:'er_consult_return_ward';}
  return result;
 }catch(e){return fail(/^er_(?:consult|test)_[a-z_]+$/.test(e.message)?e.message:'er_consult_source_changed',step);}
}
