// V0.8: settings snapshot contains only enumerated time windows, never patient data.
const RETRIEVAL_DEFAULTS080=Object.freeze({Admission:'6M',OPD:'1Y',ER:'1Y',Surgery:'1Y',Catheterization:'1Y',Oncology:'1Y',Lab:'6M',Imaging:'6M',EKG:'6M',Pathology:'1Y',Endoscopy:'6M',Others:'6M'});
function validRetrieval080(s){return !!s&&typeof s==='object'&&!Array.isArray(s)&&Object.keys(s).length===12&&Object.keys(RETRIEVAL_DEFAULTS080).every(k=>Object.hasOwn(s,k)&&['OFF','1W','2W','1M','3M','6M','1Y','2Y','4Y'].includes(s[k]));}
function retrievalBounds080(settings,now=new Date()){
 if(!validRetrieval080(settings))throw Error('timeline_settings');
 const parts=Object.fromEntries(new Intl.DateTimeFormat('en-CA',{timeZone:'Asia/Taipei',year:'numeric',month:'2-digit',day:'2-digit'}).formatToParts(now).map(x=>[x.type,x.value]));
 const y=+parts.year,m=+parts.month-1,d=+parts.day,base=new Date(Date.UTC(y,m,d));
 const key=t=>t.toISOString().slice(0,10),lower={};
 const months={'1M':1,'3M':3,'6M':6,'1Y':12,'2Y':24,'4Y':48};
 for(const [k,v] of Object.entries(settings)){
  if(v==='OFF'){lower[k]=null;continue;}
  if(v==='1W'||v==='2W'){lower[k]=key(new Date(base.getTime()-(v==='1W'?7:14)*86400000));continue;}
  const first=new Date(Date.UTC(y,m-months[v],1));first.setUTCDate(Math.min(d,new Date(Date.UTC(first.getUTCFullYear(),first.getUTCMonth()+1,0)).getUTCDate()));lower[k]=key(first);
 }
 // Keep the existing 1Y view for shorter intervals; only expand to cover requested longer windows.
 const view=Object.values(settings).includes('4Y')?'4Y':Object.values(settings).includes('2Y')?'2Y':'1Y';
 return {today:key(base),lower,settings:{...settings},view};
}
function retrievalCategory080(r){
 if(r.type==='Culture')return 'Lab';
 if(r.type==='PDF')return ['Imaging','EKG','Endoscopy','Others'].includes(r.category)?r.category:'Others';
 if(r.type==='Treatment')return ['Surgery','Catheterization','Oncology'].includes(r.category)?r.category:null;
 return Object.hasOwn(RETRIEVAL_DEFAULTS080,r.type)?r.type:null;
}
function retrievalLower080(r,b){const k=retrievalCategory080(r);return k&&Object.hasOwn(b.lower,k)?b.lower[k]:undefined;}
function withinPersonalRange080(r,b,allowUnknown=false){const low=retrievalLower080(r,b);if(typeof low!=='string')return false;const date=r.type==='Admission'?r.discharge:r.date;return allowUnknown&&date===''||typeof date==='string'&&/^\d{4}-\d{2}-\d{2}$/.test(date)&&Number.isFinite(Date.parse(date))&&new Date(date).toISOString().slice(0,10)===date&&date>=low&&date<=b.today;}
/* Kept separate from V0.3.3 lookup/fill code. Collection itself does not transfer or persist note contents. Separate explicit V0.5 staging only. */
const previews=new Map();let timelineBusy=false;
function previewJobForSender(sender){
 if(sender.url!==chrome.runtime.getURL('preview.html')||sender.frameId!==0||!sender.tab)return null;
 return [...previews.values()].find(j=>!j.cancelled&&j.previewTabId===sender.tab.id)||null;
}
function clearCaptureJob(job){
 job.cancelled=true;job.records=[];job.examinations=[];job.erConsult=null;previews.delete(job.id);
}
async function openCapturePreview(job){
 if(!job||job.cancelled||previews.get(job.id)!==job)return bad('timeline_preview_expired');
 if(job.previewOpening)return job.previewOpening;
 job.previewOpening=(async()=>{
  if(Number.isInteger(job.previewTabId)){try{const tab=await chrome.tabs.get(job.previewTabId);if(tab.url===chrome.runtime.getURL('preview.html'))return await activateTab(tab.id)?{ok:true}:bad('import_focus');}catch{}}
  if(job.cancelled||previews.get(job.id)!==job)return bad('timeline_preview_expired');
  const tab=await chrome.tabs.create({url:chrome.runtime.getURL('preview.html'),active:true});
  if(job.cancelled||previews.get(job.id)!==job){try{await chrome.tabs.remove(tab.id);}catch{}return bad('timeline_preview_expired');}
  job.previewTabId=tab.id;
  await saveCaptureCache(job);
  if(Number.isInteger(tab.windowId))try{await chrome.windows.update(tab.windowId,{focused:true});}catch{}
  return {ok:true};
 })();
 try{return await job.previewOpening;}finally{job.previewOpening=null;}
}

function expectedTimelinePath(site){
 if(isLocal(site.origin)&&site.path.endsWith('/mock_his.html'))return site.path.replace(/mock_his\.html$/,'mock_timeline.html');
 return '/WebApplication/OtherIndependentProj/PatientBasicInfoEdit/EMRTimeLine.aspx';
}
// Snapshot only the document ID, not patient text or report URLs. A reused tab
// must have a new document after the normal Portal postback.
function timelineDocumentProbe(){return true;}
async function snapshotTimelineTabs(tabs,hisTabId,site){
 const prior=new Map();
 for(const tab of tabs){
  if(tab.id===hisTabId)continue;
  try{const u=new URL(tab.url);if(u.origin!==site.origin||u.pathname!==expectedTimelinePath(site))continue;
   const r=await run(tab.id,timelineDocumentProbe,[]);if(r?.documentId&&r.result===true)prior.set(tab.id,r.documentId);
  }catch{}
 }
 return prior;
}
async function findTimeline(hisTabId,oldTabs,site,mrn,job,prior=new Map()){
 const deadline=Date.now()+24000;let last='timeline_no_navigation';
 while(Date.now()<deadline){
  if(job.cancelled)return bad('timeline_cancelled');
  await wait(400);const all=await chrome.tabs.query({});const valid=[];
  for(const tab of all){
   // Old tabs are eligible only when snapshotted before the native click and
   // their document has changed. Unchanged/stale documents are never read.
   // Edge may attribute a native popup to the currently active Workspace,
   // or retain the opener from an earlier patient. Do not use tab order,
   // window ID, focus or opener as a discovery/identity condition.
   if(tab.id!==hisTabId&&oldTabs.has(tab.id)&&!prior.has(tab.id))continue;
   if(tab.status==='loading')continue;
   try{const url=new URL(tab.url);if(url.origin!==site.origin||url.pathname!==expectedTimelinePath(site))continue;
    const r=await run(tab.id,probeTimeline,[site.origin,mrn]);
    if(tab.id!==hisTabId&&oldTabs.has(tab.id)&&(!r?.documentId||r.documentId===prior.get(tab.id)))continue;
    last='timeline_controls';
    if(r?.result?.ok&&r.documentId)valid.push({tabId:tab.id,documentId:r.documentId});
    else if(r?.result?.code)last=r.result.code;
   }catch{last='timeline_access';}
  }
  if(valid.length>1)return bad('timeline_tab_ambiguous');
  if(valid.length===1)return {ok:true,...valid[0]};
 }
 return bad(last);
}
// Use calendar months, clamping end-of-month dates (e.g. Aug 31 -> Feb 28).
function calendarBounds(now=new Date()){
 const key=d=>`${d.getFullYear()}-${String(d.getMonth()+1).padStart(2,'0')}-${String(d.getDate()).padStart(2,'0')}`;
 const ago=months=>{const first=new Date(now.getFullYear(),now.getMonth()-months,1);const last=new Date(first.getFullYear(),first.getMonth()+1,0).getDate();first.setDate(Math.min(now.getDate(),last));return key(first);};
 return {half:ago(6),year:ago(12),today:key(now)};
}
function inRange(record,bounds){if(bounds.lower)return withinPersonalRange080(record,bounds);const date=record.type==='Admission'?record.discharge:record.date;return typeof date==='string'&&date>=(record.type==='Admission'?bounds.half:bounds.year)&&date<=bounds.today;}
function summarizeRecords(records){
 const admission=records.filter(r=>r.type==='Admission').sort((a,b)=>b.discharge.localeCompare(a.discharge)||b.admit.localeCompare(a.admit));
 const seen=new Set();const stays=admission.filter(r=>{const key=JSON.stringify(r);if(seen.has(key))return false;seen.add(key);return true;});
 // Keep all eligible stays, all distinct visible versions, and every OPD/ER event.
 return [...stays,...records.filter(r=>r.type!=='Admission').sort((a,b)=>a.date.localeCompare(b.date))];
}
async function activateTab(tabId){
 for(let attempt=0;attempt<3;attempt++){
  try{
   const tab=await chrome.tabs.update(tabId,{active:true});
   if(Number.isInteger(tab?.windowId)&&chrome.windows?.update)await chrome.windows.update(tab.windowId,{focused:true});
   const current=await chrome.tabs.get(tabId);
   if(current?.id===tabId&&current.active===true){
    if(Number.isInteger(current.windowId)&&chrome.windows?.get){const win=await chrome.windows.get(current.windowId);if(!win.focused)throw Error('not focused');}
    return true;
   }
  }catch{}
  await wait(250);
 }
 return false;
}
function examinationMonth(now=new Date()){
 const d=new Date(now.getFullYear(),now.getMonth()-1,1);d.setDate(Math.min(now.getDate(),new Date(d.getFullYear(),d.getMonth()+1,0).getDate()));return `${d.getFullYear()}-${String(d.getMonth()+1).padStart(2,'0')}-${String(d.getDate()).padStart(2,'0')}`;
}
function inExamRange(r,bounds){if(bounds.lower)return withinPersonalRange080(r,bounds,['PDF','Treatment'].includes(r.type));const low=r.type==='Lab'?bounds.month:['Pathology','Treatment'].includes(r.type)?bounds.year:bounds.half;return typeof r.date==='string'&&r.date>=low&&r.date<=bounds.today;}
function summarizeExams(records){const seen=new Set();return records.filter(r=>{if(!r.key)return true;const k=JSON.stringify(['PDF','Treatment'].includes(r.type)&&r.date?[r.type,r.category||'',r.date,r.sections]:[r.type,r.key,r.sections]);if(seen.has(k))return false;seen.add(k);return true;}).sort((a,b)=>(a.date||'9999-99-99').localeCompare(b.date||'9999-99-99')||(a.time||'').localeCompare(b.time||'')||a.type.localeCompare(b.type));}
// The visible timeline tooltip is the event date; keep any conflicting PDF date
// explicit rather than silently rewriting the report. No inferred dates.
function buildPDFRecord(result,eventDate,index,type='PDF',eventTime=''){
 const date=eventDate||result.date||'',sections=[{label:result.title,text:result.text}];
 if(eventDate)sections.push({label:'日期來源',text:'Portal 時間軸提示：'+eventDate+(eventTime?' '+eventTime+'（手術開始）':'')+(result.date&&result.date!==eventDate?'；PDF 內辨識日期：'+result.date+'（兩者不同，以時間軸事件日期排列及篩選，請核對）':'')});
 if(result.totalPages>30&&result.pagesRead===5)sections.push({label:'擷取範圍（部分報告）',text:`僅擷取前 5 頁（原報告共 ${result.totalPages} 頁）；其餘頁面未讀取，請核對原始報告。`});
 return {type,date,...(type==='Treatment'&&eventDate&&eventTime?{time:eventTime}:{}),key:'auto-'+index,sections};
}
// Keep the original DOM index even when a previous event is excluded.
// PDF already uses the confirmed tooltip date for final range checks. Other point
// events use a conservative seven-day guard band; actual report dates still win.
// Admission, Lab (including culture), and Pathology may span multiple dates or
// have different date semantics, so no new date-based exclusion for these types.
function planTimelineReads(events,hints,bounds,priorSkipped={},priorUnknown={}){
 const skipped={...priorSkipped},unknown={...priorUnknown},protectedDates={},known={},queue=[];
 const valid=d=>typeof d==='string'&&/^\d{4}-\d{2}-\d{2}$/.test(d)&&Number.isFinite(Date.parse(d))&&new Date(d).toISOString().slice(0,10)===d;
 const guard=day=>valid(day)?new Date(Date.parse(day)-7*86400000).toISOString().slice(0,10):'';
 const tokens=new Map();for(const e of events){const t=e.eventToken||e.pdfToken;if(t)tokens.set(t,(tokens.get(t)||0)+1);}
 const byToken=new Map(),byTime=new Map(),ambiguous=new Set();for(const h of hints||[]){if(!h||tokens.get(h.token)!==1||!valid(h.date))continue;if(byToken.has(h.token)&&byToken.get(h.token)!==h.date)ambiguous.add(h.token);else byToken.set(h.token,h.date);if(typeof h.time==='string'&&/^(?:[01]\d|2[0-3]):[0-5]\d(?::[0-5]\d)?$/.test(h.time)){if(byTime.has(h.token)&&byTime.get(h.token)!==h.time)ambiguous.add(h.token);else byTime.set(h.token,h.time);}}
 // Legacy preparation without markers (tests/older callers) retains its statistics.
 for(const e of events)if(e.eventToken||e.pdfToken)unknown[e.type]=0;
 for(let index=0;index<events.length;index++){
  const e=events[index],type=e.type,token=e.eventToken||e.pdfToken;
  const date=token&&!ambiguous.has(token)?byToken.get(token)||'':'';
  const personalLow=bounds.lower?retrievalLower080(e,bounds):undefined;
  if(bounds.lower&&personalLow===null){skipped[type]=(skipped[type]||0)+1;continue;}
  if(bounds.lower&&personalLow===undefined){/* Unclassified supported event: retain for review rather than pre-exclude. */}
  if(!date){if(token)unknown[type]=(unknown[type]||0)+1;queue.push({...e,index,eventDate:''});continue;}
  known[type]=(known[type]||0)+1;
  const low=bounds.lower?personalLow:['OPD','ER','Treatment'].includes(type)?bounds.year:bounds.half;
  const canSkip=['PDF','Treatment'].includes(type)?valid(low)&&valid(bounds.today)&&(date<low||date>bounds.today):['OPD','ER','Imaging'].includes(type)&&guard(low)&&date<guard(low);
  if(canSkip){skipped[type]=(skipped[type]||0)+1;continue;}
  if(['Admission','Lab','Pathology'].includes(type)||!['PDF','Treatment'].includes(type)&&valid(low)&&date<low)protectedDates[type]=(protectedDates[type]||0)+1;
  queue.push({...e,index,eventDate:date,...(type==='Treatment'&&byTime.has(token)?{eventTime:byTime.get(token)}:{})});
 }
 return {queue,skipped,unknown,protectedDates,known};
}
// Only inspect orders from the latest uniquely identified ER visit, not historical visits.
function inspectERConsultOrders(records,incomplete=false){
 const visits=(records||[]).filter(r=>r.type==='ER');
 if(incomplete)return {status:'unknown',code:'er_consult_incomplete',entries:[]};
 if(!visits.length)return {status:'no_er',entries:[]};
 if(visits.some(r=>!/^\d{4}-\d{2}-\d{2}$/.test(r.date||'')))return {status:'unknown',code:'er_consult_visit_date',entries:[]};
 const date=visits.map(r=>r.date).sort().at(-1),latest=visits.filter(r=>r.date===date);
 const arrival=r=>{
  const s=(r.sections||[]).filter(x=>x.label==='Patient movement').map(x=>x.text).join(' ').normalize('NFKC');
  const find=label=>[...new Set([...s.matchAll(new RegExp('(\\d{4})[/-](\\d{1,2})[/-](\\d{1,2})\\s+(\\d{1,2}):(\\d{2})(?::(\\d{2}))?\\s*'+label,'g'))].filter(m=>`${m[1]}-${m[2].padStart(2,'0')}-${m[3].padStart(2,'0')}`===date).map(m=>`${m[4].padStart(2,'0')}:${m[5]}:${m[6]||'00'}`))];
  const a=find('來診'),t=find('檢傷');return a.length===1?a[0]:!a.length&&t.length===1?t[0]:'';
 };
 const options=latest.map(r=>({r,time:arrival(r)})).sort((a,b)=>b.time.localeCompare(a.time));
 if(options.length>1&&(options.some(x=>!x.time)||options[0].time===options[1].time))return {status:'unknown',date,code:'er_consult_visit_time',entries:[]};
 const {r,time}=options[0];const orders=(r.sections||[]).filter(s=>s.label==='Physician orders'&&typeof s.text==='string'&&s.text.trim());
 if(!orders.length)return {status:'unknown',date,time,code:'er_consult_orders_missing',entries:[]};
 // Chinese orders such as 照會 外科部(...) or 照會: 外科部, plus explicit English consult orders.
 // A mention elsewhere in the note or an isolated word in a longer order is not enough.
 const candidate=orders.some(s=>/(?:^|[,，;；、\n])\s*(?:照會|會診)\s*[:：]?\s*[\p{Script=Han}A-Za-z]|(?:^|[,，;；、\n])\s*consult(?:ation)?\s*[:：]?\s+[A-Za-z]/iu.test(s.text.normalize('NFKC')));
 const movement=(r.sections||[]).filter(s=>s.label==='Patient movement').map(s=>s.text).join(' ').normalize('NFKC');
 const triages=[...new Set([...movement.matchAll(/(\d{4})[/-](\d{1,2})[/-](\d{1,2})\s+(\d{1,2}):(\d{2})(?::(\d{2}))?\s*檢傷/g)].map(m=>`${m[1]}-${m[2].padStart(2,'0')}-${m[3].padStart(2,'0')} ${m[4].padStart(2,'0')}:${m[5]}:${m[6]||'00'}`))];
 const triage=triages.length===1?triages[0].split(' '):[];
 return {status:candidate?'candidate':'no_order',date,time,requireTime:options.length>1,entries:[],...(triage.length?{triageDate:triage[0],triageTime:triage[1]}:{})};
}
async function readExaminationEvent(origin,mrn,index){return globalThis.__clinicalExamination060?.read(origin,mrn,index)??{ok:false,code:'exam_template_unknown'};}
function confirmedOngoingAdmission(pending,completed,wardDates,today){
 const valid=d=>typeof d==='string'&&/^\d{4}-\d{2}-\d{2}$/.test(d)&&Number.isFinite(Date.parse(d))&&new Date(d).toISOString().slice(0,10)===d&&d<=today;
 const dates=[...new Set((wardDates||[]).map(d=>String(d).replaceAll('/','-')).filter(valid))].sort();
 const candidates=pending.filter(x=>valid(x.date)).sort((a,b)=>b.date.localeCompare(a.date));
 const newest=candidates[0];
 if(newest&&(dates.length?newest.date===dates.at(-1):newest.explicitOngoing===true||newest.firstCurrent===true)&&candidates[1]?.date!==newest.date&&!completed.some(x=>x.admit>=newest.date||x.discharge>newest.date))return newest;
 // No date can be filled when there is no date evidence. A unique, verified
 // first-row without completed summary may still be a normal current stay.
 const unknown=pending.filter(x=>x.firstCurrent===true&&!x.date);
 if(!dates.length&&unknown.length===1&&!candidates.length)return unknown[0];
 return null;
}
async function timelineWorkflow(sender,ticket,onStarted=null){
 const c=await config();if(!c.his||!c.workspace||!ticket||ticket.workspaceDocumentId!==sender.documentId||!/^\d{1,32}$/.test(ticket.mrn)||!Number.isInteger(ticket.hisTabId)||typeof ticket.hisDocumentId!=='string')return bad('timeline_context');
 if(isLocal(c.workspace.origin)&&!isLocal(c.his.origin))return bad('destination');
 if(!matches(await chrome.tabs.get(ticket.hisTabId),c.his))return bad('origin');
 const verify=await run(ticket.hisTabId,extractPatient,[ticket.mrn],ticket.hisDocumentId);if(!verify?.result?.ok||verify.result.patient.mrn!==ticket.mrn)return bad('timeline_context');
 if(ticket.settings!==undefined&&!validRetrieval080(ticket.settings))return bad('timeline_settings');
 await clearCaptureCache();
 for(const j of previews.values())clearCaptureJob(j);
 const captureId=crypto.randomUUID();
 const job={id:captureId,previewTabId:null,status:'running',stage:'正在開啟 EMR 時間軸',total:0,done:0,counts:{Admission:0,OPD:0,ER:0},errors:[],records:[],skipped:{Admission:0,OPD:0,ER:0},unknown:{Admission:0,OPD:0,ER:0},raw:{Admission:0,OPD:0,ER:0},read:{Admission:0,OPD:0,ER:0},outside:{Admission:0,OPD:0,ER:0},accepted:{Admission:0,OPD:0,ER:0},bounds:calendarBounds(),cancelled:false};job.importContext={workspaceTabId:sender.tab?.id,workspaceDocumentId:sender.documentId,workspaceSite:{...c.workspace},mrn:ticket.mrn,startedAt:Date.now()};if(ticket.existingCaseId){job.importContext.refresh=ticket.manualInitial!==true;job.importContext.manualInitial=ticket.manualInitial===true;job.importContext.caseId=ticket.existingCaseId;job.importContext.settings={...ticket.settings};}job.bounds.month=examinationMonth();if(ticket.settings)job.bounds=retrievalBounds080(ticket.settings);job.examinations=[];job.examResults={Lab:0,Culture:0,Imaging:0,Pathology:0,PDF:0,Treatment:0};job.examOutside={...job.examResults};job.deferredPDF=0;previews.set(captureId,job);
 if(onStarted)onStarted({ok:true,started:true});
 let timeline=null,autoAdmission=false,foreground=null;const records=[],examinations=[],pendingAdmissions=[],completedAdmissions=[];
 try{
  // Bind the newly created Case before reporting any job metadata; retry after preparation as before.
  if(!job.importContext.caseId&&typeof bindPreviewCase==='function')await bindPreviewCase(job);
  if(job.importContext.caseId){
   const ctx=job.importContext;
   try{const probe=await run(ctx.workspaceTabId,workspaceImportTarget,[ctx.workspaceSite.origin,ctx.mrn,ctx.caseId,null,ctx.startedAt,'auto-probe',!!ctx.refresh,!!ctx.manualInitial],ctx.workspaceDocumentId);autoAdmission=probe?.documentId===ctx.workspaceDocumentId&&probe?.result?.ok===true;}catch{}
  }
  job.autoAdmission=autoAdmission;
  foreground=await makeForegroundGuard([ticket.hisTabId],job.importContext.workspaceTabId);
  job.pdfReady=await ensurePDFOffscreen();
  // Native Portal navigation and DOM reads run without activating either tab.
  if(job.cancelled)throw Error('timeline_cancelled');
  const tabsBefore=await chrome.tabs.query({});const oldTabs=new Set(tabsBefore.map(t=>t.id));const prior=await snapshotTimelineTabs(tabsBefore,ticket.hisTabId,c.his);for(const id of prior.keys())foreground.track(id);const opened=await run(ticket.hisTabId,openTimelineEntry,[c.his.origin,ticket.mrn,verify.result.dates?.[0]||''],ticket.hisDocumentId,'MAIN');if(!opened?.result?.ok)throw Error(opened?.result?.code||'timeline_link');
  job.stage='已送出時間軸開啟操作，等待新分頁或原時間軸重新載入及身分核對';
  timeline=await findTimeline(ticket.hisTabId,oldTabs,c.his,ticket.mrn,job,prior);if(!timeline.ok)throw Error(timeline.code);
  await foreground.restoreIfStolen(timeline.tabId);
  if(job.cancelled)throw Error('timeline_cancelled');
  // Read the verified timeline in its existing tab, even when inactive.
  job.stage='設定 '+(job.bounds.view||'1Y')+'、Stack 並掃描事件';const prep=await run(timeline.tabId,prepareTimeline,[c.his.origin,ticket.mrn,job.bounds,true,true],timeline.documentId);if(!prep?.result?.ok)throw Error(prep?.result?.code||'timeline_controls');
  if(job.cancelled)throw Error('timeline_cancelled');
  const scanned=prep.result.events;
  let hintResult;job.stage='讀取時間軸提示日期並提前篩選';
  if(scanned.some(e=>e.eventToken||e.pdfToken)){
   try{hintResult=(await run(timeline.tabId,readPDFEventHints,[c.his.origin,ticket.mrn,true],timeline.documentId,'MAIN'))?.result;}catch{}
   if(hintResult&&!hintResult.ok&&['timeline_patient_mismatch','restricted','origin'].includes(hintResult.code))throw Error(hintResult.code);
  }
  if(job.cancelled)throw Error('timeline_cancelled');
  const plan=planTimelineReads(scanned,hintResult?.ok&&Array.isArray(hintResult.hints)?hintResult.hints:[],job.bounds,prep.result.skipped||job.skipped,prep.result.unknown||job.unknown);
  const events=plan.queue,firstAdmissionIndex=events.findIndex(x=>x.type==='Admission');job.total=events.length;job.skipped=plan.skipped;job.unknown=plan.unknown;job.hintKnown=plan.known;job.protectedDates=plan.protectedDates;
  for(const k of ['Lab','Imaging','Pathology','PDF','Treatment'])if(prep.result.raw&&k in prep.result.raw){job.counts[k]=0;job.read[k]=0;job.outside[k]=0;job.accepted[k]=0;}
  for(const e of events)job.counts[e.type]=(job.counts[e.type]||0)+1;
  job.deferredPDF=prep.result.deferredPDF||0;job.raw=prep.result.raw||Object.fromEntries(Object.keys(job.counts).map(k=>[k,job.counts[k]+(job.skipped[k]||0)]));
  if(typeof bindPreviewCase==='function')await bindPreviewCase(job);
  if(!autoAdmission&&job.importContext.caseId){
   const ctx=job.importContext;
   try{const probe=await run(ctx.workspaceTabId,workspaceImportTarget,[ctx.workspaceSite.origin,ctx.mrn,ctx.caseId,null,ctx.startedAt,'auto-probe',!!ctx.refresh,!!ctx.manualInitial],ctx.workspaceDocumentId);autoAdmission=probe?.documentId===ctx.workspaceDocumentId&&probe?.result?.ok===true;}catch{}
   job.autoAdmission=autoAdmission;
  }
  // No automatic Preview tab or foreground switch.
  job.stage='逐筆讀取病歷及檢查報告；請勿操作 Portal 時間軸';
  if(events.some(e=>['Lab','Imaging','Pathology'].includes(e.type)))await chrome.scripting.executeScript({target:{tabId:timeline.tabId,documentIds:[timeline.documentId]},files:['examination.js']});
  for(let i=0;i<events.length;i++){
   if(job.cancelled)throw Error('timeline_cancelled');
   const {type,index:originalIndex}=events[i];
   if(['PDF','Treatment'].includes(type)){
    job.read[type]++;
    if(!job.pdfReady&&type==='PDF'){job.done=i+1;job.deferredPDF++;job.errors.push({index:i+1,type,code:'pdf_engine_missing'});continue;}
    let source;try{source=await run(timeline.tabId,readPDFSource,[c.his.origin,ticket.mrn,originalIndex,events[i].eventDate||'',job.pdfReady===true],timeline.documentId);}catch{}
    if(job.cancelled)throw Error('timeline_cancelled');
    let result=source?.result||{ok:false,code:'pdf_script_failed'};
    const eventDate=result.ok&&result.pdfToken&&result.pdfToken===events[i].pdfToken?events[i].eventDate||'':'';
    if(result.ok&&!result.html)result=await parseBackgroundPDF(job,result);
    if(job.cancelled)throw Error('timeline_cancelled');
    job.done=i+1;
    if(result.ok){const r=result.html?{type:'Treatment',date:result.date,key:'auto-'+originalIndex,sections:[{label:result.title,text:result.text},{label:'日期來源',text:'放射療程：'+result.courseStart+' ～ '+result.courseEnd+(eventDate?'；時間軸事件：'+eventDate:'') }]}:buildPDFRecord(result,eventDate,originalIndex,type,eventDate?events[i].eventTime||'':'');if(events[i].category)r.category=events[i].category;if((!job.bounds.lower&&r.date==='')||inExamRange(r,job.bounds))examinations.push(r);else job.examOutside[type]++;}
    else{if(result.code==='pdf_engine_missing')job.deferredPDF++;job.errors.push({index:i+1,type,code:result.code});if(['timeline_patient_mismatch','restricted','origin'].includes(result.code))throw Error(result.code);}
    continue;
   }
   const isExam=['Lab','Imaging','Pathology'].includes(type);
   const r=await run(timeline.tabId,isExam?readExaminationEvent:readTimelineEvent,[c.his.origin,ticket.mrn,originalIndex,...(type==='Admission'?[events[i].eventDate||'',{first:i===firstAdmissionIndex,wardDate:verify.result.dates?.[0]||'',today:job.bounds.today}]:[])],timeline.documentId);job.done=i+1;job.read[type]++;
   if(isExam){
    if(r?.result?.ok){for(const e of r.result.examinations||[]){if(inExamRange(e,job.bounds))examinations.push(e);else job.examOutside[e.type]++;}for(const code of r.result.warnings||[])job.errors.push({index:i+1,type,code});}
    else{const code=r?.result?.code||'exam_record_timeout';job.errors.push({index:i+1,type,code});if(['timeline_patient_mismatch','restricted','origin'].includes(code))throw Error(code);}
    continue;
   }
   if(r?.result?.ok&&(r.result.ongoingAdmission||r.result.firstCurrent===true)&&type==='Admission'){pendingAdmissions.push({date:r.result.ongoingAdmission,index:i+1,explicitOngoing:r.result.explicitOngoing===true,firstCurrent:r.result.firstCurrent===true});continue;}
   if(r?.result?.ok){const record=r.result.record;if(record.type==='Admission')completedAdmissions.push(record);if(inRange(record,job.bounds))records.push(record);else job.outside[events[i].type]++;}
   else{
    const code=r?.result?.code||'timeline_record_timeout';
    // In the user's current-admission workflow the first admission is the
    // current encounter. The exact no-completed-discharge result is expected
    // (the reader already passed fresh-document + MRN/restriction checks).
    // Never suppress another error, or the same code on an older admission.
    if(type==='Admission'&&i===firstAdmissionIndex&&code==='timeline_no_completed_discharge'){job.ongoingExcluded=1;continue;}
    job.errors.push({index:i+1,type:events[i].type,code});
    if(['timeline_patient_mismatch','timeline_admission_mrn_missing','restricted','origin','timeline_record_timeout','timeline_event_ambiguous'].includes(code))throw Error(code);
   }
  }
  const current=confirmedOngoingAdmission(pendingAdmissions,completedAdmissions,verify.result.dates,job.bounds.today);
  for(const p of pendingAdmissions){
   if(p.index===firstAdmissionIndex+1){
    // Some first admissions return a pending candidate but not a confirmed
    // date. They still do not require a discharge summary. Only fill an
    // admission date when the independent date/chronology check succeeds.
    job.ongoingExcluded=1;
    if(p===current)job.currentAdmissionDate=p.date||'';
   }else job.errors.push({index:p.index,type:'Admission',code:'timeline_no_completed_discharge'});
  }
  // Admission OFF: do not read excluded records. An explicit same-day ER transfer and unique ward date can still establish the link.
  if(!job.currentAdmissionDate&&job.bounds.lower?.Admission===null&&(verify.result.dates||[]).length===1){
   const d=verify.result.dates[0].replaceAll('/','-');if(d<=job.bounds.today&&typeof admissionERChief==='function'&&admissionERChief(records,d))job.currentAdmissionDate=d;
  }
  const erIncomplete=events.filter(e=>e.type==='ER').length!==records.filter(r=>r.type==='ER').length+(job.outside.ER||0);
  job.erConsult=inspectERConsultOrders(records,erIncomplete);
  if(job.erConsult.status==='candidate'&&!job.cancelled){
   job.stage='最新急診有照會醫囑，開始查詢照會';
   job.erConsult=await collectIntegratedERConsult(job,ticket,c.his,job.erConsult,null,foreground);
  }
  if(['failed','unknown'].includes(job.erConsult.status))job.errors.push({code:job.erConsult.code});
  job.records=job.cancelled?[]:summarizeRecords(records);job.examinations=job.cancelled?[]:summarizeExams(examinations);for(const r of job.examinations)job.examResults[r.type]++;for(const r of job.records)job.accepted[r.type]++;job.status=job.errors.length?'partial':'done';job.stage='讀取結束';job.scanFinished=true;
 }catch(e){job.erConsult={status:'unknown',code:'er_consult_incomplete',entries:[]};job.status='partial';job.stage='擷取停止';job.errors.push({code:typeof e.message==='string'&&/^(timeline_[a-z_]+|restricted|origin)$/.test(e.message)?e.message:'timeline_access'});job.records=job.cancelled?[]:summarizeRecords(records);job.examinations=job.cancelled?[]:summarizeExams(examinations);for(const r of job.examinations)job.examResults[r.type]++;for(const r of job.records)job.accepted[r.type]++;}
 finally{foreground?.dispose();if(timeline?.ok)try{await run(timeline.tabId,clearTimelineState,[],timeline.documentId);}catch{}await closePDFOffscreen();}
 // Auto-import only a complete, verified capture with no actual errors or warnings; the current admission without discharge summary is a normal skip.
 if(autoAdmission&&!job.cancelled){
  if(job.scanFinished===true&&job.status==='done'&&!job.errors.length&&!job.deferredPDF&&job.done===job.total&&job.erConsult?.returnWard!=='failed'&&!(job.examinations||[]).some(x=>x.sections?.some(s=>s.label==='擷取範圍（部分報告）')||(['PDF','Treatment'].includes(x.type)&&!x.date))){
   job.stage='擷取完成，正在自動匯入 Workspace';
   const result=await importBoundJob(job,true);job.importOutcome=result?.ok?'ok':result?.code||'import_access';
   job.stage=result?.ok?'擷取並匯入完成':'擷取完成，匯入需核對';
  }else{job.importOutcome='import_review_required';job.stage='擷取結束，請在 Workspace 核對未擷取項目';}
 }
 if(!job.cancelled)await saveCaptureCache(job);
 return {ok:true};
}
chrome.tabs.onRemoved.addListener(tabId=>{void (async()=>{
 await restoreCaptureCache();
 for(const job of previews.values()){
  if(job.importContext?.workspaceTabId===tabId){clearCaptureJob(job);await clearCaptureCache();continue;}
  if(job.previewTabId===tabId){job.previewTabId=null;await saveCaptureCache(job);}
 }
})().catch(()=>{});});
chrome.tabs.onUpdated?.addListener((tabId,change)=>{if(change.status!=='loading')return;void (async()=>{
 await restoreCaptureCache();
 for(const job of previews.values())if(job.importContext?.workspaceTabId===tabId){clearCaptureJob(job);await clearCaptureCache();}
})().catch(()=>{});});
function previewReply(msg,sender){
 if(sender.url!==chrome.runtime.getURL('preview.html')||sender.frameId!==0||!sender.tab)return bad('access');
 const j=previewJobForSender(sender);if(!j)return bad('timeline_preview_expired');
 if(msg.type==='preview:clear'){if(j.importing||j.importSubmitted&&!j.importVerified)return bad('busy');clearCaptureJob(j);return {ok:true};}
 if(msg.type==='preview:pdf-add'||msg.type==='preview:pdf-remove'){
  if(j.cancelled||j.status==='running'||j.importing||j.importSubmitted||j.errors.some(e=>['timeline_patient_mismatch','restricted','origin','timeline_admission_mrn_missing'].includes(e.code)))return bad('pdf_locked');
  if(msg.type==='preview:pdf-add'){
   const {date,title,text,mrn,confirmed}=msg;const category=msg.category||'Others';if(!['Imaging','EKG','Endoscopy','Others'].includes(category))return bad('pdf_date');
   if(confirmed!==true||mrn!==j.importContext?.mrn)return bad('pdf_identity');
   if(typeof date!=='string'||!/^\d{4}-\d{2}-\d{2}$/.test(date)||!Number.isFinite(Date.parse(date))||new Date(date).toISOString().slice(0,10)!==date||!inExamRange({type:'PDF',date,category},j.bounds))return bad('pdf_date');
   if(typeof title!=='string'||!title.trim()||title.length>200||typeof text!=='string'||!text.trim()||text.length>100000)return bad('pdf_text');
   const explicit=[...text.matchAll(/(?:MRN|病歷號(?:碼)?|\bID)\s*[:：]\s*(\d{5,32})\b/gi)].map(m=>m[1]);if(explicit.some(x=>x!==mrn))return bad('pdf_identity');
   if(j.examinations.some(r=>r.type==='PDF'&&r.date===date&&r.sections[0].label===title.trim()&&r.sections[0].text===text.trim()))return bad('pdf_duplicate');
   if(j.examinations.filter(r=>r.type==='PDF').length>=30)return bad('pdf_text');
   j.pdfSeq=(j.pdfSeq||0)+1;j.examinations=summarizeExams([...j.examinations,{type:'PDF',date,category,key:'manual-'+j.pdfSeq,sections:[{label:title.trim(),text:text.trim()}]}]);
  }else{j.examinations=j.examinations.filter(r=>!['PDF','Treatment'].includes(r.type)||r.key!==msg.key);}
  j.examResults.PDF=j.examinations.filter(r=>r.type==='PDF').length;
  j.examResults.Treatment=j.examinations.filter(r=>r.type==='Treatment').length;
 }
 return {ok:true,autoAdmission:!!j.autoAdmission,currentAdmissionDate:j.importContext?.refresh?'':j.currentAdmissionDate||'',importOutcome:j.importOutcome||'',importing:!!j.importing,importSubmitted:!!j.importSubmitted,importVerified:!!j.importVerified,refresh:!!j.importContext?.refresh,status:j.status,stage:j.stage,total:j.total,done:j.done,counts:j.counts,skipped:j.skipped,unknown:j.unknown,hintKnown:j.hintKnown,protectedDates:j.protectedDates,raw:j.raw,read:j.read,outside:j.outside,accepted:j.accepted,bounds:j.bounds,errors:j.errors,records:j.status==='running'?[]:j.records,examinations:j.status==='running'?[]:j.examinations,examResults:j.examResults,examOutside:j.examOutside,deferredPDF:j.deferredPDF,erConsult:j.status==='running'?null:j.erConsult||inspectERConsultOrders(j.records,true),pdfReady:!!j.pdfReady};
}
