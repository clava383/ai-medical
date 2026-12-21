/* V0.4.4: MAIN-world entry only; isolated-world read-only helpers. */
function openTimelineEntry(origin,mrn,latestDate){
 const fail=code=>({ok:false,code});
 if(location.origin!==origin||!/^\d{1,32}$/.test(mrn))return fail('origin');
 const norm=s=>String(s??'').normalize('NFKC').trim();
 const visible=e=>!!e?.getClientRects().length&&getComputedStyle(e).visibility==='visible';
 const anchors=[...document.querySelectorAll('a[title="EMR時間軸"]')].filter(visible);
 const bound=anchors.filter(a=>{const row=a.closest('tr');return row&&[...row.cells].some(c=>norm(c.innerText)===mrn);});
 const input=document.getElementById('NTUHWeb1_QueryInPatientPersonAccountControl1_tbxChartNoInput');
 let candidates=bound.length?bound:anchors.length===1&&norm(input?.value)===mrn?anchors:[];
 if(!candidates.length)return fail('timeline_link');
 const sig=a=>[a.getAttribute('href'),a.getAttribute('onclick'),a.getAttribute('target')].join('|');
 // Different admission rows can link to the same patient's timeline. Select only a unique
 // latest admission, using the date already verified by extractPatient (not row position).
 if(candidates.length>1&&candidates.some(a=>sig(a)!==sig(candidates[0]))){
  const date=s=>{const m=norm(s).match(/^(\d{4})[/-](\d{1,2})[/-](\d{1,2})$/);return m?`${m[1]}/${m[2].padStart(2,'0')}/${m[3].padStart(2,'0')}`:null;};
  const latest=date(latestDate);
  if(!latest)return fail('timeline_link_ambiguous');
  candidates=candidates.filter(a=>[...a.closest('tr').cells].some(c=>date(c.innerText)===latest));
  if(candidates.length!==1)return fail('timeline_link_ambiguous');
 }
 const a=candidates[0],href=a.getAttribute('href')||'';
 // Invoke only the exact ASP.NET postback represented by the verified anchor, in MAIN world.
 // Do not evaluate href text or construct a session URL. Retain normal click for other links.
 const post=href.match(/^javascript:\s*__doPostBack\('([A-Za-z0-9_$]+)',''\)\s*;?$/);
 if(/^javascript:/i.test(href)){
  if(!post||post[1].replace(/\$/g,'_')!==a.id)return fail('timeline_postback_format');
  if(typeof window.__doPostBack!=='function')return fail('timeline_postback_missing');
 }
 // Return before navigation may destroy the document. Success here means scheduled only.
 setTimeout(()=>{if(a.isConnected&&visible(a)){if(post&&!a.getAttribute('onclick'))window.__doPostBack(post[1],'');else a.click();}},100);
 return {ok:true};
}
function probeTimeline(origin,mrn){
 if(location.origin!==origin)return {ok:false,code:'origin'};
 if(!document.getElementById('1y')||!document.getElementById('cbstack'))return {ok:false,code:'timeline_controls'};
 // The visible timeline header shown in HIS ends with ") MRN" before the controls.
 // Read only the first few lines, and never return or log any patient identifiers.
 const lines=(document.body?.innerText||'').normalize('NFKC').split(/\r?\n/).slice(0,15).map(s=>s.replace(/(?:\[\s*禁\s*\]|【\s*禁\s*】|\(\s*禁\s*\))/g,'').trim());
 const headers=lines.filter(line=>/\([^()]*\)\s*\d{1,32}\s*$/.test(line));
 if(headers.length!==1)return {ok:false,code:'timeline_header'};
 const line=headers[0];
 if(/禁止|限制查閱/.test(line))return {ok:false,code:'restricted'};
 const id=line.match(/\)\s*(\d{1,32})\s*$/)?.[1];
 if(id!==mrn)return {ok:false,code:'timeline_patient_mismatch'};
 return {ok:true};
}
async function prepareTimeline(origin,mrn,bounds,includeExams=false,includePDF=false){
 const fail=code=>({ok:false,code});const wait=ms=>new Promise(r=>setTimeout(r,ms));
 if(location.origin!==origin||!/^\d{1,32}$/.test(mrn))return fail('origin');
 const view=['1Y','2Y','4Y'].includes(bounds?.view)?bounds.view:'1Y';
 const viewButtons=[...document.querySelectorAll('button,input[type=button],input[type=submit]')].filter(e=>(e.value||e.textContent||'').trim()===view);
 const year=document.getElementById(view.toLowerCase())||(viewButtons.length===1?viewButtons[0]:null),stack=document.getElementById('cbstack');
 if(!year||!stack||stack.type!=='checkbox'||year.disabled||stack.disabled||!document.getElementById('iframe1'))return fail('timeline_controls');
 const selectors={Admission:'.vis-item.vis-range.lightpink',OPD:'.vis-item.vis-box.lightorange',ER:'.vis-item.vis-box.lightred'};
 const norm=s=>String(s??'').normalize('NFKC').replace(/\s+/g,' ').trim();
 const descriptor=(el,type)=>{
  const content=el.querySelector('.vis-item-content');
  const attrs=[el.getAttribute('data-start'),el.getAttribute('data-end'),el.getAttribute('title'),content?.getAttribute('title')];
  const category=({'電':'EKG','鏡':'Endoscopy','超':'Imaging','外':'Surgery','導':'Catheterization','化':'Oncology','放':'Oncology'})[norm(content?.textContent)];
  return {type,...(['PDF','Treatment'].includes(type)&&category?{category}:{}),signature:JSON.stringify([type,el.getAttribute('data-id'),...attrs,norm(el.innerText)]),hint:[...attrs,norm(el.innerText)].filter(Boolean).join(' '),attrs,el};
 };
 const examTypes={'驗':'Lab','影核':'Imaging','病':'Pathology',...(includePDF?{'電':'PDF','鏡':'PDF','超':'PDF','外':'Treatment','導':'Treatment','化':'Treatment','放':'Treatment'}:{})};
 const collect=()=>{const base=Object.entries(selectors).flatMap(([type,sel])=>[...document.querySelectorAll(sel)].filter(e=>e.getClientRects().length).map(e=>descriptor(e,type)));
 if(includeExams)for(const e of document.querySelectorAll('.vis-item.vis-box')){const type=examTypes[norm(e.querySelector('.vis-item-content')?.textContent)];if(type&&e.getClientRects().length&&!base.some(x=>x.el===e))base.push(descriptor(e,type));}return base;};
 year.click();await wait(900);
 if(!stack.checked)stack.click();
 await wait(1000);if(!stack.checked)return fail('timeline_stack');
 let previous=null,stable=0,items=[];
 for(let i=0;i<30;i++){await wait(250);items=collect();const s=JSON.stringify(items.map(x=>x.signature));stable=s===previous?stable+1:0;previous=s;if(stable>=3)break;}
 if(stable<3)return fail('timeline_unstable');
 // Keep DOM references only in the current isolated document; never persist patient data.
 // Only prefilter unambiguous dates in event metadata. Never estimate from pixel positions.
 const key=d=>`${d.getFullYear()}-${String(d.getMonth()+1).padStart(2,'0')}-${String(d.getDate()).padStart(2,'0')}`;
 const now=new Date(),lower=bounds?.year||key(new Date(now.getFullYear()-1,now.getMonth(),now.getDate())),upper=bounds?.today||key(now);
 const parse=s=>{const m=norm(s).match(/^(\d{4})[/-](\d{1,2})[/-](\d{1,2})(?:[ T]\d{2}:\d{2}(?::\d{2})?)?$/);if(!m)return null;const t=new Date(Date.UTC(+m[1],+m[2]-1,+m[3]));return t.getUTCFullYear()===+m[1]&&t.getUTCMonth()===+m[2]-1&&t.getUTCDate()===+m[3]?`${m[1]}-${m[2].padStart(2,'0')}-${m[3].padStart(2,'0')}`:null;};
 const skipped={Admission:0,OPD:0,ER:0},unknown={Admission:0,OPD:0,ER:0};
 const raw={Admission:0,OPD:0,ER:0};if(includeExams)for(const k of Object.values(examTypes)){raw[k]=0;skipped[k]=0;unknown[k]=0;}for(const x of items)raw[x.type]++;
 items=items.filter(x=>{
  const [start,end,title,contentTitle]=x.attrs;
  // Admission range dates may be open-ended or have an ambiguous end. Leave these to the record check.
  if(includeExams||x.type==='Admission'||['Lab','Imaging','Pathology','PDF'].includes(x.type)){unknown[x.type]++;return true;}
  const candidates=[...new Set([start,title,contentTitle].map(parse).filter(Boolean))];
  if(candidates.length!==1){unknown[x.type]++;return true;}
  if(candidates[0]<lower||candidates[0]>upper){skipped[x.type]++;return false;}
  return true;
 });
 // Temporary DOM markers bind MAIN-world tooltip metadata to each exact event element.
 // They carry no patient identifiers and are not used as authorization.
 const marker='data-clinical-pdf-event-v067';
 for(const el of document.querySelectorAll(`[${marker}]`))el.removeAttribute(marker);
 const nonce=Date.now().toString(36)+'-'+Math.random().toString(36).slice(2);
 items.forEach((x,i)=>{if(includeExams||x.type==='PDF'){x.eventToken=nonce+'-'+i;x.el.setAttribute(marker,x.eventToken);if(['PDF','Treatment'].includes(x.type))x.pdfToken=x.eventToken;}});
 globalThis.__clinicalTimeline040={items,collect,mrn};
 const deferredPDF=includeExams&&!includePDF?[...document.querySelectorAll('.vis-item.vis-box')].filter(e=>e.getClientRects().length&&['電','鏡','超','外','導','化','放'].includes(norm(e.querySelector('.vis-item-content')?.textContent))).length:0;
 return {ok:true,events:items.map(x=>({type:x.type,...(x.category?{category:x.category}:{}),...(x.eventToken?{eventToken:x.eventToken}:{}),...(x.pdfToken?{pdfToken:x.pdfToken}:{})})),raw,skipped,unknown,deferredPDF};
}
async function readTimelineEvent(origin,mrn,index,verifiedHintDate="",currentContext=null){
 const fail=code=>({ok:false,code});const wait=ms=>new Promise(r=>setTimeout(r,ms));
 if(location.origin!==origin||!/^\d{1,32}$/.test(mrn))return fail('origin');
 const state=globalThis.__clinicalTimeline040,item=state?.items[index];if(!item)return fail('timeline_event');
 if(state.mrn!==mrn)return fail('timeline_patient_mismatch');
 const current=state.collect();let el=current.some(x=>x.el===item.el&&x.signature===item.signature)?item.el:null;
 if(!el){const matches=current.filter(x=>x.signature===item.signature);if(matches.length!==1)return fail('timeline_event_ambiguous');el=matches[0].el;}
 const norm=s=>String(s??'').normalize('NFKC').replace(/\r/g,'').trim();
 const date=(y,m,d)=>{const t=new Date(Date.UTC(+y,+m-1,+d));return t.getUTCFullYear()===+y&&t.getUTCMonth()===+m-1&&t.getUTCDate()===+d?`${y}-${String(m).padStart(2,'0')}-${String(d).padStart(2,'0')}`:null;};
 const dates=s=>[...new Set([...String(s??'').matchAll(/(?<!\d)(\d{4})[/-](\d{1,2})[/-](\d{1,2})(?!\d)/g)].map(m=>date(m[1],m[2],m[3])).filter(Boolean))];
 const labeled=(s,labels)=>{const m=norm(s).match(new RegExp('(?:'+labels+')\\s*[:：]?\\s*(\\d{4})[/-](\\d{1,2})[/-](\\d{1,2})(?!\\d)'));return m?date(m[1],m[2],m[3]):null;};
 const cfg={Admission:{basic:'DischargeNotePatBasic'},OPD:{basic:'TablePatientBasic',fields:[['Subjective','TableSubjectContent'],['Objective','TableObjectContent'],['Assessment','TableAssessmentContent'],['Diagnosis','TableDiagnosis'],['Planning','TablePlanningContent'],['Medication','TableDrugData'],['Orders','TableOrderInfo'],['Future schedule','TableFutureSchedule']]},ER:{basic:'TablePatientBasic',fields:[['Patient account','TablePatientAccount'],['Triage','TriageContentTable'],['Chief complaint','DrChiefCompliantTable'],['Diagnosis','DiagnosisContentTable'],['Medication','TableEmerPatientDrug'],['Physician orders','DrOrderContentTable'],['Patient movement','MovementContentTable']]}}[item.type];
 function frame(){try{const f=document.getElementById('iframe1'),d=f?.contentDocument;if(!d||d.location.origin!==origin)return null;const root=d.getElementById('UpdatePlaceHolderShowContent');return {d,root,basic:root?.querySelector(`[id="${cfg.basic}"]`),fingerprint:root?.innerText??''};}catch{return null;}}
 const before=frame();let changed=false,prior=null,stable=0,after=null;
 el.click();
 const deadline=Date.now()+15000;
 while(Date.now()<deadline){await wait(250);const f=frame();if(!f?.root||!f.basic||f.d.readyState!=='complete')continue;
  if(!before||f.d!==before.d||f.root!==before.root||f.fingerprint!==before.fingerprint)changed=true;
  if(!changed)continue;
  if(f.fingerprint&&f.fingerprint===prior)stable++;else stable=0;prior=f.fingerprint;
  if(stable>=2){after=f;break;}
 }
 if(!after)return fail('timeline_record_timeout');
 const basic=norm(after.basic.innerText);
 // The timeline document has already been bound to the verified patient. A fresh
 // iframe is still mandatory. Missing MRN in OPD/ER is not a mismatch; a clearly
 // labeled different MRN or a different ID in the known demographics format is.
 const explicitMrns=[...basic.matchAll(/(?:病歷號(?:碼)?|MRN)\s*[:：]?\s*(\d{1,32})(?!\d)/gi),...basic.matchAll(/\([^()]*\)\s*(\d{6,32})(?!\d)/g)].map(m=>m[1]);
 if(explicitMrns.some(id=>id!==mrn))return fail('timeline_patient_mismatch');
 if(/限制查閱|禁止查閱/.test(basic))return fail('restricted');
 if(item.type==='Admission'){
  const exactCell=[...after.basic.querySelectorAll('td,th')].some(c=>norm(c.innerText)===mrn);
  const standalone=mrn.length>=6&&new RegExp(`(^|[^0-9])${mrn}([^0-9]|$)`).test(basic);
  if(!explicitMrns.includes(mrn)&&!exactCell&&!standalone)return fail('timeline_admission_mrn_missing');
 }
 const result={type:item.type,sections:[]};
 const read=(id)=>[...after.root.querySelectorAll(`[id="${id}"]`)].map(n=>norm(n.innerText)).filter(Boolean);
 if(item.type==='Admission'){
  const admit=labeled(basic,'入院日(?:期)?|住院日(?:期)?|Admission Date'),discharge=labeled(basic,'出院日(?:期)?|Discharge Date');
  // The first admission row represents the current stay in the clinician's
  // workflow. Only consider it after the fresh iframe and MRN checks above.
  // Missing completed summary is expected; a real historical discharge or
  // conflicting admission date is NOT silently hidden.
  const hasSummary=[...after.root.querySelectorAll('table[id^="TableDischargeSummary"]')].some(n=>/^TableDischargeSummary\d+$/.test(n.id)&&norm(n.innerText));
  const first=currentContext?.first===true;
  const wardDate=String(currentContext?.wardDate||'').replaceAll('/','-');
  const asOf=currentContext?.today||'';
  const wardOK=/^\d{4}-\d{2}-\d{2}$/.test(wardDate)&&dates(wardDate).length===1&&wardDate<=asOf;
  const eventDays=dates(item.hint);
  const endLabel=/(?:出院日(?:期)?|Discharge Date)[ \t]*[:：]?[ \t]*([^\r\n]*)/iu.exec(basic);
  const malformedEnd=!discharge&&!!endLabel&&/^(?:\d{1,4}[/-]\d{1,2}[/-]\d{1,2})/.test(endLabel[1].trim());
  const explicitAdmit=/(?:入院日(?:期)?|住院日(?:期)?|Admission Date)[ \t]*[:：]?[ \t]*(\d{1,4}[/-]\d{1,2}[/-]\d{1,2})/iu.test(basic);
  if(first&&!hasSummary&&!malformedEnd&&(!discharge||discharge>=asOf)&&(!explicitAdmit||admit)){
   const inferred=admit||((verifiedHintDate&&(!wardOK||verifiedHintDate===wardDate))?verifiedHintDate:'')||(wardOK&&(!eventDays.length||eventDays.includes(wardDate))?wardDate:'')||(eventDays.length===1?eventDays[0]:'');
   const consistent=(!wardOK||!inferred||inferred===wardDate)&&(!eventDays.length||!inferred||eventDays.includes(inferred))&&(!verifiedHintDate||!inferred||verifiedHintDate===inferred||eventDays.includes(inferred));
   if(consistent&&(!inferred||inferred<=asOf)&&(!discharge||!inferred||discharge>=inferred))
    return {ok:true,ongoingAdmission:inferred,firstCurrent:true};
  }
  if(!discharge){
   // Only a fresh, identity-verified admission with no completed discharge can
   // become a current-stay candidate. The ward list and chronology are checked
   // separately by the orchestrator; the first Timeline row alone is not proof.
   const endLabel=/(?:出院日(?:期)?|Discharge Date)[ \t]*[:：]?[ \t]*([^\r\n]*)/iu.exec(basic);
   const explicitOngoing=/(?:出院日(?:期)?|Discharge Date)\s*[:：]?\s*(?:未出院|尚未出院|住院中|尚在住院)(?=$|[\s,，;；])/iu.test(basic);
   const emptyEnd=!endLabel||/^(?:[-–—]+|未出院|尚未出院|住院中|尚在住院|N\/A)?$/iu.test(endLabel[1].trim());
   const hasSummary=[...after.root.querySelectorAll('table[id^="TableDischargeSummary"]')].some(n=>/^TableDischargeSummary\d+$/.test(n.id)&&norm(n.innerText));
   const hints=dates(item.hint);
   // A missing admission date may be supplied by the uniquely bound Timeline
   // tooltip (or one unambiguous local event date). Never replace a conflicting
   // or malformed explicit admission date.
   const hasAdmitLabel=/(?:入院日(?:期)?|住院日期|Admission Date)/iu.test(basic);
   const blankAdmit=/(?:入院日(?:期)?|住院日期|Admission Date)[ \t]*[:：]?[ \t]*(?:[-–—]+)?[ \t]*(?:\n|$)/iu.test(basic);
   const fallback=verifiedHintDate|| (hints.length===1?hints[0]:'');
   const admissionDate=admit||((!hasAdmitLabel||blankAdmit)?fallback:'');
   if(admissionDate&&(emptyEnd||explicitOngoing)&&(!hasSummary||!!endLabel||explicitOngoing)&&
      (!hints.length||hints.includes(admissionDate))&&(!verifiedHintDate||verifiedHintDate===admissionDate||hints.includes(admissionDate)))
    return {ok:true,ongoingAdmission:admissionDate,explicitOngoing};
   return fail('timeline_no_completed_discharge');
  }
  if(!admit)return fail('timeline_no_completed_discharge');
  if(discharge<admit)return fail('timeline_no_completed_discharge');
  const today=new Date(),todayKey=`${today.getFullYear()}-${String(today.getMonth()+1).padStart(2,'0')}-${String(today.getDate()).padStart(2,'0')}`;
  if(discharge>todayKey)return fail('timeline_no_completed_discharge');
  const hints=dates(item.hint);if(hints.length&&!hints.some(d=>d===admit||d===discharge))return fail('timeline_date_conflict');
  result.date=discharge;result.admit=admit;result.discharge=discharge;
  result.sections.push({label:'住院基本資料',text:basic});
  for(const text of read('TableDischargeSummaryTitle'))result.sections.push({label:'病摘標題',text});
  // Preserve every visible version in this stay instead of guessing which version is authoritative.
  const tables=[...after.root.querySelectorAll('table[id^="TableDischargeSummary"]')].filter(n=>/^TableDischargeSummary\d+$/.test(n.id));
  for(const table of tables){const text=norm(table.innerText);if(text)result.sections.push({label:'出院病摘',text});}
  if(!result.sections.some(s=>s.label==='出院病摘'))return fail('timeline_no_completed_discharge');
 }else{
  const eventDates=dates(item.hint);let labelDate=labeled(basic,item.type==='OPD'?'門診日(?:期)?|就診日(?:期)?|看診日(?:期)?':'急診日(?:期)?|就診日(?:期)?|到院日(?:期)?|掛號日(?:期)?');
  if(item.type==='ER'){
   const movement=read('MovementContentTable').join(' ');
   // Confirmed format: YYYY/MM/DD HH:mm 來診 or 檢傷. Do not use departure dates.
   const arrival=kind=>{const matches=[...movement.matchAll(new RegExp('(\\d{4})[/-](\\d{1,2})[/-](\\d{1,2})\\s+\\d{1,2}:\\d{2}(?::\\d{2})?\\s*'+kind,'g'))];return [...new Set(matches.map(m=>date(m[1],m[2],m[3])).filter(Boolean))];};
   const visits=arrival('來診'),triages=arrival('檢傷');
   if(visits.length>1||(!visits.length&&triages.length>1))return fail('timeline_date_conflict');
   const movementDate=visits[0]||triages[0];
   if(labelDate&&movementDate&&labelDate!==movementDate)return fail('timeline_date_conflict');
   labelDate=labelDate||movementDate;
  }
  if(labelDate&&eventDates.length&&!eventDates.includes(labelDate))return fail('timeline_date_conflict');
  result.date=labelDate||(eventDates.length===1?eventDates[0]:null);
  if(!result.date)return fail('timeline_date_unknown');
  result.sections.push({label:'病人基本資料',text:basic});
  for(const [label,id] of cfg.fields)for(const text of read(id))result.sections.push({label,text});
  if(result.sections.length===1)return fail('timeline_record_empty');
 }
 return {ok:true,record:result};
}
// Execute in MAIN only: vis-timeline stores the displayed hover title in the
// page-world item object, not necessarily in the DOM title attribute.
function readPDFEventHints(origin,mrn,includeAll=false){
 const fail=code=>({ok:false,code});
 if(location.origin!==origin)return fail('origin');
 const check=()=>{const h=(document.body?.innerText||'').normalize('NFKC').split(/\r?\n/).slice(0,15).map(s=>s.replace(/(?:\[\s*禁\s*\]|【\s*禁\s*】|\(\s*禁\s*\))/g,'').trim()).filter(x=>/\([^()]*\)\s*\d{1,32}\s*$/.test(x));if(h.length!==1||h[0].match(/\)\s*(\d{1,32})\s*$/)?.[1]!==mrn)return 'timeline_patient_mismatch';if(/禁止|限制查閱/.test(h[0]))return 'restricted';return '';};
 const initial=check();if(initial)return fail(initial);
 const marker='data-clinical-pdf-event-v067';const hints=[];const seen=new Set();
 const normalizeTitle=raw=>{if(typeof raw!=='string'||raw.length>10000)return '';let s=raw;if(s.includes('<')){const t=document.createElement('template');t.innerHTML=s;s=t.content.textContent||'';}return s.normalize('NFKC').trim();};
 const validDay=(y,m,d)=>{const t=new Date(Date.UTC(+y,+m-1,+d));return t.getUTCFullYear()===+y&&t.getUTCMonth()===+m-1&&t.getUTCDate()===+d?t.toISOString().slice(0,10):'';};
 const leading=s=>{const m=s.match(/^(\d{4})[/-](\d{1,2})[/-](\d{1,2})(?=$|[\s_|｜])/);return m?validDay(m[1],m[2],m[3]):'';};
 const parse=raw=>{const s=normalizeTitle(raw);if(s.length>1000||[...s.matchAll(/\d{4}[/-]\d{1,2}[/-]\d{1,2}/g)].length!==1)return '';return leading(s);};
 for(const el of document.querySelectorAll(`.vis-item[${marker}]`)){
  const token=el.getAttribute(marker),content=el.querySelector('.vis-item-content'),label=content?.textContent.trim();if(!token||seen.has(token)||(!includeAll&&!['電','鏡','超','外','導','化','放'].includes(label)))continue;seen.add(token);
  const titles=[el.getAttribute('title'),content?.getAttribute('title')];
  try{const item=el['vis-item'];if(item?.dom?.box===el||item?.dom?.box==null&&item?.dom?.range===el){const value=typeof item.getTitle==='function'?item.getTitle():item.data?.title;titles.push(value);}}catch{}
  const treatment=el.matches('.vis-item.vis-box')&&!el.matches('.lightorange,.lightred')&&['外','化'].includes(label);
  if(treatment){
   const texts=titles.map(normalizeTitle).filter(Boolean);
   if(label==='外'&&texts.some(s=>s.includes('手術開始'))){
    // Explicit operation start wins over header date, end date, or other metadata.
    const starts=[];let invalid=false;
    for(const s of texts.filter(s=>s.includes('手術開始'))){const matches=[...s.matchAll(/手術開始(?:時間|日期)?\s*[:：]?\s*(\d{4})[/-](\d{1,2})[/-](\d{1,2})(?:[ T]+(\d{1,2}):(\d{2})(?::(\d{2}))?)?/g)];
     if(matches.length!==(s.match(/手術開始/g)||[]).length)invalid=true;
     for(const m of matches){const date=validDay(m[1],m[2],m[3]);if(!date||m[4]!==undefined&&(+m[4]>23||+m[5]>59||(m[6]!==undefined&&+m[6]>59))){invalid=true;continue;}const time=m[4]!==undefined?m[4].padStart(2,'0')+':'+m[5]+(m[6]!==undefined?':'+m[6]:''):'';starts.push({date,time});}}
    const days=[...new Set(starts.map(x=>x.date))],times=[...new Set(starts.map(x=>x.time).filter(Boolean))];if(!invalid&&days.length===1&&times.length<=1)hints.push({token,date:days[0],...(times.length?{time:times[0]}:{})});continue;
   }
   // Chemo heading is the timeline event date. Later cycle dates are not competing event dates.
   const headingDays=[...new Set(texts.map(leading).filter(Boolean))];if(headingDays.length===1)hints.push({token,date:headingDays[0]});continue;
  }
  if(includeAll)titles.push(el.getAttribute('data-start'),el.getAttribute('data-end'));
  const dates=[...new Set(titles.map(parse).filter(Boolean))];const ambiguous=titles.some(t=>typeof t==='string'&&/\d{4}[/-]\d{1,2}[/-]\d{1,2}/.test(t)&&!parse(t));if(dates.length===1&&(!includeAll||!ambiguous))hints.push({token,date:dates[0]});
 }
 const end=check();if(end)return fail(end);return {ok:true,hints};
}
function clearTimelineState(){for(const e of document.querySelectorAll('[data-clinical-pdf-event-v067]'))e.removeAttribute('data-clinical-pdf-event-v067');delete globalThis.__clinicalTimeline040;delete globalThis.__clinicalExamination060;return true;}
