importScripts('extract.js','workspace.js','timeline.js','timeline-background.js','record-map.js','record-import.js','pdf-source.js','er-consult.js','er-test.js','workspace-status-data.js','background-pdf.js','capture-cache.js','foreground-guard.js','discharge.js','orders.js','vitals.js');
const jobs=new Map(),wait=ms=>new Promise(r=>setTimeout(r,ms));
const INPUT='NTUHWeb1_QueryInPatientPersonAccountControl1_tbxChartNoInput',BUTTON='NTUHWeb1_QueryInPatientPersonAccountControl1_QueryAccountByPatientInput';
const bad=code=>({ok:false,code});
function locate(inputId,buttonId,expectedOrigin,mrn,submit){
 if(location.origin!==expectedOrigin)return {ok:false,code:'origin'};
 const input=document.getElementById(inputId),button=document.getElementById(buttonId);
 if(!input||!button||input.tagName!=='INPUT'||input.type!=='text'||button.tagName!=='INPUT'||button.type!=='submit'||button.value.trim()!=='病人查詢'||!input.form||input.form!==button.form||input.disabled||input.readOnly||button.disabled||!input.getClientRects().length||!button.getClientRects().length)return {ok:false,code:'controls'};
 if(submit){input.value=mrn;input.dispatchEvent(new Event('input',{bubbles:true}));input.dispatchEvent(new Event('change',{bubbles:true}));if(input.value!==mrn)return {ok:false,code:'controls'};setTimeout(()=>{if(input.isConnected&&button.isConnected&&input.value===mrn&&!button.disabled)button.click();},150);}
 return {ok:true,value:input.value};
}
async function run(tabId,func,args,documentId,world="ISOLATED"){const [r]=await chrome.scripting.executeScript({target:documentId?{tabId,documentIds:[documentId]}:{tabId},func,args,world});return r;}
const config=async()=> (await chrome.storage.local.get('sites')).sites||{};
const BRIDGE='workspace-import-v033';
async function installBridge(){
 const c=await config();const old=await chrome.scripting.getRegisteredContentScripts({ids:[BRIDGE]});
 if(old.length)await chrome.scripting.unregisterContentScripts({ids:[BRIDGE]});
 if(!c.workspace)return;
 const p=pattern(new URL(c.workspace.origin));if(!await chrome.permissions.contains({origins:[p]}))return;
 await chrome.scripting.registerContentScripts([{id:BRIDGE,matches:[p],js:['workspace-status.js','bridge.js'],runAt:'document_idle',allFrames:false,persistAcrossSessions:true}]);
 // Already open tabs need not wait for a reload when first registered.
 for(const tab of (await chrome.tabs.query({})).filter(t=>matches(t,c.workspace))){try{await chrome.scripting.executeScript({target:{tabId:tab.id},files:['workspace-status.js','bridge.js']});}catch{}}
}
chrome.runtime.onInstalled.addListener(()=>{void installBridge().catch(()=>{});});
chrome.runtime.onStartup.addListener(()=>{void installBridge().catch(()=>{});});
function matches(tab,site){try{const u=new URL(tab.url);return u.origin===site.origin&&u.pathname===site.path;}catch{return false;}}
function pattern(url){return `${url.protocol}//${url.hostname}/*`;}
function isLocal(origin){try{return ['localhost','127.0.0.1'].includes(new URL(origin).hostname);}catch{return false;}}
function verifyWorkspace(origin){return {ok:location.origin===origin&&document.title.trim()==='Clinical AI Workspace'};}
async function register(role,tabId){
 if(!['his','workspace'].includes(role))return bad('setup');const tab=await chrome.tabs.get(tabId),u=new URL(tab.url);
 if(!['http:','https:'].includes(u.protocol)||!(await chrome.permissions.contains({origins:[pattern(u)]})))return bad('access');
 if(role==='workspace'&&u.protocol!=='https:'&&!isLocal(u.origin))return bad('destination');
 const r=role==='his'?await run(tabId,locate,[INPUT,BUTTON,u.origin,'',false]):await run(tabId,verifyWorkspace,[u.origin]);
 if(!r?.result?.ok)return bad(role==='his'?'controls':'destination');
 const c=await config();if(c[role==='his'?'workspace':'his']?.origin===u.origin&&c[role==='his'?'workspace':'his']?.path===u.pathname)return bad('setup');
 const old=c[role];c[role]={origin:u.origin,path:u.pathname};await chrome.storage.local.set({sites:c});
 if(role==='workspace')await installBridge();
 if(old&&old.origin!==u.origin){const p=pattern(new URL(old.origin));if(!Object.values(c).some(s=>pattern(new URL(s.origin))===p))await chrome.permissions.remove({origins:[p]});}return {ok:true};
}
async function lookup(tabId,mrn,site){
 const before=await run(tabId,locate,[INPUT,BUTTON,site.origin,mrn,false]);if(!before?.result?.ok)return before?.result||bad('controls');if(!before.documentId)return bad('browser');
 const sub=await run(tabId,locate,[INPUT,BUTTON,site.origin,mrn,true],before.documentId);if(!sub?.result?.ok)return sub?.result||bad('controls');
 const deadline=Date.now()+22000;let last=null;
 while(Date.now()<deadline){await wait(500);try{const tab=await chrome.tabs.get(tabId);if(!matches(tab,site))return bad('origin');if(tab.status!=='complete')continue;const after=await run(tabId,locate,[INPUT,BUTTON,site.origin,mrn,false]);if(!after||after.documentId===before.documentId)continue;if(!after.result?.ok){last=after.result;continue;}const r=await run(tabId,extractPatient,[mrn],after.documentId);if(r.documentId!==after.documentId)continue;if(r.result?.ok||['restricted','ambiguous','incomplete'].includes(r.result?.code))return {...r.result,documentId:r.documentId};last=r.result;}catch{/* navigation can temporarily destroy document */}}
 return last||bad('timeout');
}
async function findWardTab(c,tabId){let candidates=(await chrome.tabs.query({})).filter(t=>t.id!==tabId&&matches(t,c.his));
  // If the main tab was left on Portal or ER, return through the normal menu.
  // Do not select Timeline/consult windows or guess among multiple main tabs.
  if(!candidates.length&&c.his.origin===ER_PORTAL&&c.his.path===ER_WARD_PATH){
   const mains=(await chrome.tabs.query({})).filter(t=>{try{return t.id!==tabId&&['home','er'].includes(erStartKind(new URL(t.url)));}catch{return false;}});
   if(mains.length===1){try{const ward=await routePortalMain(mains[0].id,'ward',{background:true});candidates=[await chrome.tabs.get(ward.id)].filter(t=>matches(t,c.his));}catch{return bad('his_return_ward');}}
  }
  if(candidates.length!==1)return bad('his_tab');return {ok:true,tabId:candidates[0].id};}
async function workflow(tabId,mrn,demo,documentId=null){
 const c=await config();if(!c.workspace||(!demo&&!c.his))return bad('setup');const dest=await chrome.tabs.get(tabId);if(!matches(dest,c.workspace))return bad('destination');
 // Local mock destination is allowed only for local mock HIS, never a real HIS.
 if(!demo&&isLocal(c.workspace.origin)&&!isLocal(c.his.origin))return bad('destination');
 const placeholder={mrn:demo?'0000004':mrn,name:'測試',age:'1y0m',sex:'F'};
 const probe=await run(tabId,fillWorkspace,[placeholder,c.workspace.origin,true,documentId?mrn:null],documentId);if(!probe?.result?.ok)return probe?.result||bad('form');if(!probe.documentId)return bad('browser');
 let hisContext=null;let patient={mrn:'0000004',name:'測試病人丁',age:'42y0m',sex:'F'};
 if(!demo){const ward=await findWardTab(c,tabId);if(!ward.ok)return ward;const r=await lookup(ward.tabId,mrn,c.his);if(!r.ok)return r;patient=r.patient;if(patient.mrn!==mrn)return bad('verify');hisContext={hisTabId:ward.tabId,hisDocumentId:r.documentId};}
 if(!matches(await chrome.tabs.get(tabId),c.workspace))return bad('destination');
 const r=await run(tabId,fillWorkspace,[patient,c.workspace.origin,false,documentId?mrn:null],probe.documentId);return r?.result?.ok?{ok:true,...(!demo&&documentId&&hisContext?{timelineTicket:{...hisContext,mrn,workspaceDocumentId:probe.documentId}}:{})}:r?.result||bad('verify');
}
chrome.runtime.onMessage.addListener((msg,sender,reply)=>{
 if(sender.id!==chrome.runtime.id)return;
 if(msg.target==='clinical-pdf-offscreen')return;
 if(msg.type==='pdf:heartbeat'){if(sender.url===chrome.runtime.getURL(OFFSCREEN_PDF_PATH)&&!sender.tab)reply({ok:true});return;}
 if(msg.type==='er-test:get'||msg.type==='er-test:clear'){reply(erTestReply(msg,sender));return;}
 if(msg.type==='er-test:start'){if(sender.url!==chrome.runtime.getURL('popup.html'))return;startERTest(msg).then(reply,()=>reply(bad('access')));return true;}
 if(msg.type==='preview:get'||msg.type==='preview:clear'||msg.type==='preview:pdf-add'||msg.type==='preview:pdf-remove'){(async()=>{await restoreCaptureCache();const job=previewJobForSender(sender);const r=previewReply(msg,sender);if(msg.type==='preview:clear'&&r.ok)await clearCaptureCache();else if(['preview:pdf-add','preview:pdf-remove'].includes(msg.type)&&r.ok)await saveCaptureCache(job);return r;})().then(reply,()=>reply(bad('access')));return true;}
 if(msg.type==='preview:stage'){(async()=>{await restoreCaptureCache();const job=previewJobForSender(sender);const r=await stagePreviewImport(msg,sender);if(job&&msg.confirmed===true){job.importOutcome=r?.ok?'ok':r?.code||'import_access';await saveCaptureCache(job);}return r;})().then(reply,()=>reply(bad('import_access')));return true;}
 if(msg.type==='workspace:retrieval-status'||msg.type==='workspace:open-preview'){
  (async()=>{const c=await config();if(!c.workspace||sender.frameId!==0||!sender.tab||!sender.documentId||!matches({url:sender.url},c.workspace)||!matches(await chrome.tabs.get(sender.tab.id),c.workspace))return bad('destination');
   await restoreCaptureCache();const match=workspaceStatusJob(previews,sender,msg);if(!match)return msg.type==='workspace:retrieval-status'?{ok:true,status:'idle'}:bad('timeline_preview_expired');
   if(msg.type==='workspace:open-preview'){
    const ctx=match.job.importContext;const check=await run(sender.tab.id,workspaceImportTarget,[c.workspace.origin,ctx.mrn,ctx.caseId,null,ctx.startedAt,'preview',!!ctx.refresh,!!ctx.manualInitial],sender.documentId);
    if(!check?.result?.ok||check.documentId!==sender.documentId||!workspaceStatusJob(previews,sender,msg))return bad('import_case');
    return await openCapturePreview(match.job);
   }
   return workspaceStatusSnapshot(match.job);
  })().then(reply,()=>reply(bad('access')));return true;
 }
 if(msg.type==='bridge:progress-vitals'){
  (async()=>{
   const c=await config();
   if(!c.workspace||!c.his||sender.frameId!==0||!sender.tab||!sender.documentId||!matches({url:sender.url},c.workspace)||!matches(await chrome.tabs.get(sender.tab.id),c.workspace)||typeof msg.request!=='string'||!/^[0-9a-f-]{36}$/i.test(msg.request))return bad('destination');
   if(isLocal(c.workspace.origin)&&!isLocal(c.his.origin))return bad('destination');
   if(timelineBusy||[...previews.values()].some(j=>j.importing)||[...jobs.values()].some(j=>j.status==='running'))return bad('busy');
   timelineBusy=true;
   try{return await vitalsWorkflow(sender,msg.request,c);}finally{timelineBusy=false;}
  })().then(reply,()=>reply(bad('vitals_access')));return true;
 }
 if(msg.type==='bridge:progress-orders'){
  (async()=>{
   const c=await config();
   if(!c.workspace||!c.his||sender.frameId!==0||!sender.tab||!sender.documentId||!matches({url:sender.url},c.workspace)||!matches(await chrome.tabs.get(sender.tab.id),c.workspace)||typeof msg.request!=='string'||!/^[0-9a-f-]{36}$/i.test(msg.request))return bad('destination');
   if(isLocal(c.workspace.origin)&&!isLocal(c.his.origin))return bad('destination');
   if(timelineBusy||[...previews.values()].some(j=>j.importing)||[...jobs.values()].some(j=>j.status==='running'))return bad('busy');
   timelineBusy=true;
   try{return await ordersWorkflow(sender,msg.request,c);}finally{timelineBusy=false;}
  })().then(reply,()=>reply(bad('orders_access')));return true;
 }
 if(msg.type==='bridge:discharge'){
  (async()=>{
   const c=await config();
   if(!c.workspace||!c.his||sender.frameId!==0||!sender.tab||!sender.documentId||!matches({url:sender.url},c.workspace)||!matches(await chrome.tabs.get(sender.tab.id),c.workspace)||typeof msg.request!=='string'||!/^[0-9a-f-]{36}$/i.test(msg.request))return bad('destination');
   if(isLocal(c.workspace.origin)&&!isLocal(c.his.origin))return bad('destination');
   if(timelineBusy||[...previews.values()].some(j=>j.importing)||[...jobs.values()].some(j=>j.status==='running'))return bad('busy');
   timelineBusy=true;
   try{return await dischargeWorkflow(sender,msg.request,c);}finally{timelineBusy=false;}
  })().then(reply,()=>reply(bad('discharge_access')));return true;
 }
 if(msg.type==='bridge:capture'||msg.type==='bridge:refresh'){
  let replied=false;const answer=r=>{if(!replied){replied=true;reply(r);}};
  (async()=>{const c=await config();if(!c.workspace||!c.his||sender.frameId!==0||!sender.tab||!sender.documentId||!matches({url:sender.url},c.workspace)||!matches(await chrome.tabs.get(sender.tab.id),c.workspace))return bad('destination');
   if(isLocal(c.workspace.origin)&&!isLocal(c.his.origin))return bad('destination');
   if(timelineBusy||[...previews.values()].some(j=>j.importing)||[...jobs.values()].some(j=>j.status==='running'))return bad('busy');timelineBusy=true;
   try{
    const tabId=sender.tab.id,doc=sender.documentId;
    const probe=await run(tabId,workspaceImportTarget,[c.workspace.origin,null,null,null,0,'capture-probe'],doc);
    if(!probe?.result?.ok||probe.documentId!==doc)return probe?.result?.ok?bad('import_case'):probe?.result||bad('import_case');
    const {caseId,mrn,refresh}=probe.result;
    const pref=await run(tabId,readRetrievalSettings080,[c.workspace.origin],doc);
    if(!pref?.result?.ok||!validRetrieval080(pref.result.settings))return bad('timeline_settings');
    const ward=await findWardTab(c,tabId);if(!ward.ok)return ward;
    const patient=await lookup(ward.tabId,mrn,c.his);if(!patient.ok)return patient;if(patient.patient?.mrn!==mrn)return bad('verify');
    const again=await run(tabId,workspaceImportTarget,[c.workspace.origin,mrn,caseId,null,0,'capture-probe'],doc);
    if(!again?.result?.ok||again.documentId!==doc||again.result.refresh!==refresh)return bad('import_case');
    const prefsAgain=await run(tabId,readRetrievalSettings080,[c.workspace.origin],doc);
    if(!prefsAgain?.result?.ok||!validRetrieval080(prefsAgain.result.settings)||Object.keys(RETRIEVAL_DEFAULTS080).some(k=>pref.result.settings[k]!==prefsAgain.result.settings[k]))return bad('timeline_settings');
    return await timelineWorkflow(sender,{hisTabId:ward.tabId,hisDocumentId:patient.documentId,mrn,workspaceDocumentId:doc,settings:pref.result.settings,existingCaseId:caseId,manualInitial:!refresh},answer);
   }catch{return bad('timeline_access');}finally{timelineBusy=false;}
  })().then(answer,()=>answer(bad('timeline_access')));return true;
 }
 // A stale pre-0.8.7 Create Case listener must not start a capture.
 if(msg.type==='timeline:start'){reply(bad('manual_capture_required'));return;}
 if(msg.type==='bridge:hello'||msg.type==='bridge:start'){
  (async()=>{const c=await config();if(!c.workspace||sender.frameId!==0||!sender.tab||!sender.documentId||!matches({url:sender.url},c.workspace)||!matches(await chrome.tabs.get(sender.tab.id),c.workspace))return bad('destination');
   if(msg.type==='bridge:hello')return {ok:true,version:chrome.runtime.getManifest().version};
   if(timelineBusy||[...previews.values()].some(j=>j.importing)||[...jobs.values()].some(j=>j.status==='running'))return bad('busy');
   const tabId=sender.tab.id,job={status:'running'};jobs.set(tabId,job);
   try{const r=await run(tabId,readWorkspaceMRN,[c.workspace.origin],sender.documentId);if(!r?.result?.ok)return job.result=r?.result||bad('form');const prefs=await run(tabId,readRetrievalSettings080,[c.workspace.origin],sender.documentId);if(!prefs?.result?.ok||!validRetrieval080(prefs.result.settings)){if(!isLocal(c.workspace.origin)||!c.his||!isLocal(c.his.origin))return job.result=bad('retrieval_settings');}const out=await workflow(tabId,r.result.mrn,false,sender.documentId);if(out?.timelineTicket)out.timelineTicket.settings=prefs?.result?.ok&&validRetrieval080(prefs.result.settings)?prefs.result.settings:{...RETRIEVAL_DEFAULTS080};return job.result=out;}
   catch{return job.result=bad('access');}finally{job.status='done';setTimeout(()=>{if(jobs.get(tabId)===job)jobs.delete(tabId);},60000);}
  })().then(reply,()=>reply(bad('access')));return true;
 }
 if(sender.url!==chrome.runtime.getURL('popup.html'))return;
 (async()=>{
  if(msg.type==='config:get')return {ok:true,config:await config()};
  if(msg.type==='config:repair'){if(timelineBusy||[...previews.values()].some(j=>j.importing)||[...jobs.values()].some(j=>j.status==='running'))return bad('busy');await installBridge();return {ok:true};}
  if(msg.type==='config:set'){if(timelineBusy||[...previews.values()].some(j=>j.importing)||[...jobs.values()].some(j=>j.status==='running'))return bad('busy');return register(msg.role,msg.tabId);}
  if(msg.type==='config:clear'){if(timelineBusy||[...previews.values()].some(j=>j.importing)||[...jobs.values()].some(j=>j.status==='running'))return bad('busy');await chrome.storage.local.remove('sites');await installBridge();const p=await chrome.permissions.getAll();if(p.origins?.length)await chrome.permissions.remove({origins:p.origins});jobs.clear();for(const j of previews.values()){j.cancelled=true;j.records=[];j.examinations=[];j.erConsult=null;}previews.clear();await clearCaptureCache();return {ok:true};}
  if(!Number.isInteger(msg.tabId))return bad('access');
  if(msg.type==='job:status'){const j=jobs.get(msg.tabId);return j?{status:j.status,result:j.result}:{status:'idle'};}
  if(msg.type==='job:start'){
   if(timelineBusy||[...previews.values()].some(j=>j.importing)||[...jobs.values()].some(j=>j.status==='running'))return bad('busy');const mrn=String(msg.mrn||'').normalize('NFKC').trim();if(!msg.demo&&!/^\d{1,32}$/.test(mrn))return bad('invalid');
   const job={status:'running'};jobs.set(msg.tabId,job);void workflow(msg.tabId,mrn,msg.demo===true).catch(()=>bad('access')).then(result=>{job.status='done';job.result=result;setTimeout(()=>{if(jobs.get(msg.tabId)===job)jobs.delete(msg.tabId);},60000);});return {ok:true};
  }return bad('access');
 })().then(reply,()=>reply(bad('access')));return true;
});
