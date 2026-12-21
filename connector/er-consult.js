/* ER consult proof-of-concept. Follow normal authenticated UI, never copy session
 * URLs or send requests to report endpoints. Only the latest verified ER visit.
 * Results stay in Preview memory until explicit, verified Workspace import. */
const ER_ORIGIN='https://ehisaw.ntuh.gov.tw';
const ER_ENTRY='/WebApplication/Emergency/EmergencyConfirmDiagnosisOrder.aspx';
// Executed in a single, bound browser document. No external closure dependencies.
function erConsultDOM(mode,origin,mrn,date,time='',extra={}){
 const fail=code=>({ok:false,code});
 if(location.origin!==origin)return fail('er_consult_origin');
 const norm=s=>String(s??'').normalize('NFKC').replace(/\s+/g,' ').trim();
 const visible=e=>!!e&&e.getClientRects().length>0&&getComputedStyle(e).visibility==='visible'&&getComputedStyle(e).display!=='none';
 const byId=id=>document.getElementById(id);
 const enabled=e=>visible(e)&&!e.disabled&&e.getAttribute('aria-disabled')!=='true';
 const click=e=>{if(!enabled(e))return fail('er_consult_controls');setTimeout(()=>{if(e.isConnected&&enabled(e))e.click();},80);return {ok:true};};
 const unique=a=>a.length===1?a[0]:null;
 const anchors=label=>[...document.querySelectorAll('a')].filter(a=>enabled(a)&&norm(a.innerText)===label);
 const dates=s=>[...new Set([...norm(s).matchAll(/(?<!\d)(\d{4})[/-](\d{1,2})[/-](\d{1,2})(?!\d)/g)].map(m=>`${m[1]}-${m[2].padStart(2,'0')}-${m[3].padStart(2,'0')}`))];
 const times=s=>[...norm(s).matchAll(/(?<!\d)(\d{1,2}):(\d{2})(?::(\d{2}))?(?!\d)/g)].map(m=>`${m[1].padStart(2,'0')}:${m[2]}:${m[3]||'00'}`);
 const explicit=s=>[...norm(s).matchAll(/(?:病歷號(?:碼)?|\bMRN)\s*[:：]?\s*(\d{1,32})(?!\d)/gi)].map(m=>m[1]);
 // Only recognize explicit restriction or denial, not the standalone display marker.
 const denied=s=>/禁止查閱|限制查閱|無權限查閱|沒有查閱權限|存取被拒|Access denied/i.test(s);
 if(mode==='home'){
  if(origin!=='https://ihisaw.ntuh.gov.tw'||location.pathname!=='/WebApplication/InPatient/Ward/OpenWard.aspx')return fail('er_consult_origin');
  const img=byId('PortalImg');return click(img);
 }
 if(mode==='erHome'){
  if(origin!=='https://ehisaw.ntuh.gov.tw'||location.pathname!=='/WebApplication/Emergency/EmergencyConfirmDiagnosisOrder.aspx')return fail('er_consult_origin');
  const links=anchors('Portal').filter(a=>{try{const u=new URL(a.href);return u.origin==='https://portal.ntuh.gov.tw'&&u.pathname==='/General/Redirect.aspx'&&!u.username&&!u.password&&!a.closest('[hidden],[inert],[disabled],[aria-disabled="true"],.disabled');}catch{return false;}});
  return links.length===1?click(links[0]):fail('er_consult_return_link');
 }
 // Standalone menu route: only the ordinary, scoped Portal menu link.
 // JS hover events may open a menu, but do not set the browser's CSS :hover.
 // For a verified CSS-hover-collapsed menu, activate its normal hyperlink
 // without altering page CSS, copying session URLs, or touching permissions.
 if(['menuMedical','menuEmergency','menuEntry','wardMenuMedical','wardMenuSub','wardMenuEntry'].includes(mode)){
  const ward=mode.startsWith('wardMenu'),subLabel=ward?'診間病房':'急診系統',entryLabel=ward?'病房作業':'急診醫療';
  const menuMode=ward?({wardMenuMedical:'menuMedical',wardMenuSub:'menuEmergency',wardMenuEntry:'menuEntry'})[mode]:mode;
  if(origin!=='https://portal.ntuh.gov.tw'||location.pathname!=='/General/NewRedirect.aspx')return fail('er_consult_origin');
  const medical=anchors('醫療系統').filter(a=>a.matches('a.dropdown-toggle[data-toggle="dropdown"]')&&a.getAttribute('href')==='#');
  if(medical.length!==1)return fail(medical.length?'er_consult_menu_ambiguous':'er_consult_menu_medical');
  const med=medical[0],scope=med.closest('li');if(!scope)return fail('er_consult_menu_structure');
  const isEntry=a=>!a.classList.contains('btn')&&a.getAttribute('target')==='_self'&&(()=>{try{const u=new URL(a.href);return u.origin===(ward?'https://ihisaw.ntuh.gov.tw':'https://ehisaw.ntuh.gov.tw')&&u.pathname===(ward?'/WebApplication/InPatient/Ward/RedirectToNewMenuLayout.aspx':'/WebApplication/Emergency/EmergencyConfirmDiagnosisOrder.aspx')&&!u.username&&!u.password;}catch{return false;}})();
  const visibleEmergency=()=>anchors(subLabel).filter(a=>scope.contains(a)&&a.getAttribute('href')==='#');
  const visibleEntry=sub=>anchors(entryLabel).filter(a=>sub.contains(a)&&isEntry(a));
  const blocked=e=>e.matches('[hidden],[inert],[disabled],[aria-hidden="true"],[aria-disabled="true"],.disabled,.hidden,.hide,.d-none')||e.style.display==='none'||['hidden','collapse'].includes(e.style.visibility)||e.style.opacity==='0';
  const safePath=(e,until)=>{for(let n=e;n;n=n.parentElement){if(blocked(n))return false;if(n===until)return true;}return false;};
  // Require a concrete stylesheet rule that opens this very menu on hover.
  // An unknown/explicitly hidden/disabled item is never treated as a menu.
  const hoverRule=menu=>{
   const scan=rules=>{for(const rule of rules){
    if(rule.selectorText&&rule.style&&/^(block|flex|grid|inline-block|inline-flex|table)$/.test(rule.style.getPropertyValue('display').trim())){
     for(const selector of rule.selectorText.split(',')){
      const sel=selector.trim();if(!/:hover\s*>\s*[^>+~:()]+$/.test(sel)||/[()]/.test(sel))continue;
      try{if(menu.matches(sel.replace(/:hover\b/g,'')))return true;}catch{}
     }
    }else if(rule.cssRules){try{if(rule.conditionText&&rule.type===4&&!matchMedia(rule.conditionText).matches)continue;if(scan(rule.cssRules))return true;}catch{}}
   }return false;};
   for(const sheet of document.styleSheets){try{if(!sheet.disabled&&scan(sheet.cssRules))return true;}catch{}}return false;
  };
  const collapsedRoute=()=>{
   const all=[...scope.querySelectorAll('a')],em=all.filter(a=>norm(a.textContent)===subLabel&&a.getAttribute('href')==='#');
   if(em.length!==1)return null;
   const e=em[0],sub=e.closest('li'),top=sub?.parentElement;
   if(!sub||sub===scope||e.parentElement!==sub||med.parentElement!==scope||top?.parentElement!==scope||!top.matches('ul.dropdown-menu'))return null;
   const dest=[...sub.querySelectorAll('a')].filter(a=>norm(a.textContent)===entryLabel&&isEntry(a));
   if(dest.length!==1)return null;
   const link=dest[0],row=link.closest('li'),menu=row?.parentElement;
   if(!row||row===sub||link.parentElement!==row||menu?.parentElement!==sub||!menu.matches('ul.dropdown-menu'))return null;
   if(!safePath(link,scope)||!safePath(med,scope)||denied(norm(e.textContent))||denied(norm(link.textContent)))return null;
   let collapsed=false;
   for(let n=link;n&&n!==scope;n=n.parentElement){const st=getComputedStyle(n);
    if(st.visibility!=='visible'||st.opacity==='0'||st.pointerEvents==='none')return null;
    if(st.display==='none'){if((n!==top&&n!==menu)||!hoverRule(n))return null;collapsed=true;}
   }
   return collapsed?{link,emergency:e}:null;
  };
  const openMenu=(a,ready)=>{
   if(!enabled(a)||!safePath(a,scope))return fail('er_consult_controls');
   // A JS-driven hover menu may respond to these events. A CSS :hover menu
   // will not; keep the normal click path and the scoped link fallback.
   const li=a.closest('li');for(const target of [li,a])if(target){
    target.dispatchEvent(new MouseEvent('mouseover',{bubbles:true,cancelable:true,view:window}));
    target.dispatchEvent(new MouseEvent('mouseenter',{bubbles:false,cancelable:true,view:window}));
   }
   if(!ready())setTimeout(()=>{if(a.isConnected&&enabled(a)&&safePath(a,scope)&&!ready())a.click();},80);
   return {ok:true};
  };
  const emergencies=visibleEmergency();if(emergencies.length>1)return fail('er_consult_menu_ambiguous');
  const route=collapsedRoute();
  if(menuMode==='menuMedical')return emergencies.length===1||route?{ok:true}:openMenu(med,()=>visibleEmergency().length>0||!!collapsedRoute());
  const emergency=unique(emergencies);
  if(!emergency&&!route)return fail('er_consult_menu_emergency');
  const sub=(emergency||route.emergency).closest('li');if(!sub||sub===scope||!scope.contains(sub))return fail('er_consult_menu_structure');
  const entries=visibleEntry(sub);if(entries.length>1)return fail('er_consult_menu_ambiguous');
  if(menuMode==='menuEmergency')return entries.length===1||route?{ok:true}:openMenu(emergency,()=>visibleEntry(sub).length>0||!!collapsedRoute());
  const entry=unique(entries);if(entry)return safePath(entry,scope)?click(entry):fail('er_consult_controls');
  if(route){setTimeout(()=>{if(!route.link.isConnected)return;const current=collapsedRoute();if(current?.link===route.link||(visibleEntry(sub).length===1&&visibleEntry(sub)[0]===route.link&&safePath(route.link,scope)))route.link.click();},80);return {ok:true,via:'hover-menu-link'};}
  return fail('er_consult_menu_entry');
 }
 if(mode==='homeEntry'||mode==='entry'){
  // Use only the visible homepage shortcut. No menu expansion, session URL
  // reconstruction, or programmatic access to hidden links.
  const candidates=anchors('急診醫療').filter(a=>{try{const u=new URL(a.href);return a.classList.contains('btn')&&a.classList.contains('btn-danger')&&a.getAttribute('type')==='button'&&a.getAttribute('target')==='_self'&&u.origin==='https://ehisaw.ntuh.gov.tw'&&u.pathname==='/WebApplication/Emergency/EmergencyConfirmDiagnosisOrder.aspx'&&!u.username&&!u.password;}catch{return false;}});
  if(candidates.length>1)return fail('er_consult_home_ambiguous');
  const a=unique(candidates);if(!a)return fail('er_consult_home_button');
  return mode==='homeEntry'?{ok:true}:click(a);
 }
 // Standalone ER list contains only visit number, triage and name in some layouts.
 const patientLinks=()=>[...document.querySelectorAll('a[id]')].filter(a=>enabled(a)&&/^ctl00_EmerSimplePatientList1_PatientListGrid_ctl\d+_lbtnName$/.test(a.id));
 const listSnapshot=()=>patientLinks().map(a=>({node:a,row:a.closest('tr'),text:norm(a.closest('tr')?.innerText),id:a.id}));
 const changed=(before,after)=>before.length!==after.length||after.some((x,i)=>x.node!==before[i]?.node||x.row!==before[i]?.row||x.text!==before[i]?.text||x.id!==before[i]?.id);
 const visitHeader=()=>{
  // Use visible leaf cells in the selected patient's top demographic table,
  // not the left search input or free-text orders.
  const cells=[...document.querySelectorAll('td,th')].filter(c=>visible(c)&&!c.querySelector('table'));
  const ids=cells.map(c=>({c,m:norm(c.innerText).match(/^(?:病|病歷號(?:碼)?|MRN)\s*[:：]\s*(\d{1,32})$/i)})).filter(x=>x.m);
  if(ids.length!==1)return {ok:false,code:'er_consult_selected_header'};
  const {c,m}=ids[0],table=c.closest('table');
  const triage=cells.map(c=>({c,m:norm(c.innerText).match(/^檢傷\s*[:：]\s*(\d{4})[/-](\d{1,2})[/-](\d{1,2})\s+(\d{1,2}):(\d{2})(?::(\d{2}))?$/)})).filter(x=>x.m&&x.c.closest('table')===table);
  if(triage.length!==1)return {ok:false,code:'er_consult_selected_date'};
  const t=triage[0].m,d=`${t[1]}-${t[2].padStart(2,'0')}-${t[3].padStart(2,'0')}`,tm=`${t[4].padStart(2,'0')}:${t[5]}:${t[6]||'00'}`;
  const parsed=new Date(d+'T00:00:00Z');if(!Number.isFinite(parsed.getTime())||parsed.toISOString().slice(0,10)!==d||+t[4]>23||+t[5]>59||+(t[6]||0)>59)return {ok:false,code:'er_consult_selected_date'};
  return {ok:true,mrn:m[1],date:d,time:tm,node:c,triage:triage[0].c,restricted:denied(norm(table.innerText))};
 };
 if(mode==='search'){
  if(location.pathname!=='/WebApplication/Emergency/EmergencyConfirmDiagnosisOrder.aspx')return fail('er_consult_origin');
  const input=byId('ctl00_EmerSimplePatientList1_txtChartNo'),btn=byId('ctl00_EmerSimplePatientList1_QueryPatListButton');
  if(!enabled(input)||input.tagName!=='INPUT'||input.type!=='text'||input.readOnly||!enabled(btn)||btn.type!=='submit'||norm(btn.value)!=='查詢'||!input.form||input.form!==btn.form)return fail('er_consult_controls');
  if(extra.trackStandalone===true)globalThis.__clinicalERSearch078={mrn,before:listSnapshot()};
  input.value=mrn;input.dispatchEvent(new Event('input',{bubbles:true}));input.dispatchEvent(new Event('change',{bubbles:true}));
  if(input.value!==mrn)return fail('er_consult_controls');return click(btn);
 }
 if(mode==='testPatient'){
  if(location.pathname!=='/WebApplication/Emergency/EmergencyConfirmDiagnosisOrder.aspx')return fail('er_consult_origin');
  const rows=listSnapshot();if(!rows.length||rows.some(x=>!x.row))return fail('er_consult_patient_list');
  if(extra.sameDocument===true){const state=globalThis.__clinicalERSearch078;if(!state||state.mrn!==mrn||!changed(state.before,rows))return fail('er_consult_query_stale');}
  // A successful native search may clear the query input. Do not require the
  // list's small display row to contain MRN or visit date. Verify after opening.
  const {node:a,text}=rows[0];if(denied(text))return fail('er_consult_restricted');
  if(explicit(text).some(x=>x!==mrn))return fail('er_consult_patient');
  const target=a.id.replace(/_/g,'$');if(!norm(a.getAttribute('href')).includes(`__doPostBack('${target}'`))return fail('er_consult_controls');
  globalThis.__clinicalERSelected078={mrn,before:visitHeader()};
  return click(a);
 }
 if(mode==='testVisit'||mode==='testConsult'){
  if(location.pathname!=='/WebApplication/Emergency/EmergencyConfirmDiagnosisOrder.aspx')return fail('er_consult_origin');
  const h=visitHeader();if(!h.ok)return fail(h.code);if(h.restricted)return fail('er_consult_restricted');
  if(mode==='testVisit'&&extra.sameDocument===true){const state=globalThis.__clinicalERSelected078;if(!state||state.mrn!==mrn)return fail('er_consult_selected_stale');const b=state.before;
   if(b.ok&&b.node===h.node&&b.triage===h.triage&&b.mrn===h.mrn&&b.date===h.date&&b.time===h.time)return fail('er_consult_selected_stale');}
  if(h.mrn!==mrn)return fail('er_consult_patient');
  if(mode==='testVisit')return {ok:true,date:h.date,time:h.time};
  if(h.date!==date||h.time!==time)return fail('er_consult_visit_date');
  const b=byId('ctl00_PatientMenu1_btnConsult');if(!enabled(b)||b.type!=='submit'||norm(b.value)!=='會診')return fail('er_consult_controls');
  return click(b);
 }
 if(mode==='patient'){
  const input=byId('ctl00_EmerSimplePatientList1_txtChartNo');if(!input||norm(input.value)!==mrn)return fail('er_consult_patient');
  const links=[...document.querySelectorAll('a[id]')].filter(a=>enabled(a)&&/^ctl00_EmerSimplePatientList1_PatientListGrid_ctl\d+_lbtnName$/.test(a.id));
  if(!links.length)return fail('er_consult_patient_list');
  const rows=links.map(a=>({a,row:a.closest('tr')}));if(rows.some(x=>!x.row||!x.row.cells.length))return fail('er_consult_patient_list');
  // User confirmed list is latest-first. Do not select an older result if top row fails.
  const {a,row}=rows[0],text=norm(row.innerText);
  if(denied(text))return fail('er_consult_restricted');
  const ids=explicit(text),exact=[...row.cells].some(c=>visible(c)&&norm(c.innerText)===mrn);
  if(ids.some(x=>x!==mrn)||(!exact&&!ids.includes(mrn)))return fail('er_consult_patient');
  const ds=dates(text);if(ds.length!==1)return fail('er_consult_visit_date');
  const discover=extra.discoverLatest===true&&date==='';
  if(!discover&&ds[0]!==date)return fail('er_consult_visit_date');
  const chosenDate=ds[0];
  let chosenTime=time;
  if(discover){
   // Standalone diagnostic: the native list is newest-first. Require a visible
   // exact MRN and one date in the first row, and reject contrary evidence.
   const others=rows.slice(1).map(x=>({d:dates(x.row.innerText),t:[...new Set(times(x.row.innerText))]}));
   if(others.some(x=>x.d.some(d=>d>chosenDate)))return fail('er_consult_visit_date');
   const ts=[...new Set(times(text))];chosenTime=ts.length===1?ts[0]:'';
   if(others.some(x=>x.d.includes(chosenDate)&&(x.t.length!==1||!chosenTime||x.t[0]>=chosenTime)))return fail('er_consult_visit_time');
  }
  // Same-day visits cannot be distinguished by date alone.
  const sameDay=rows.filter(x=>dates(x.row.innerText).includes(chosenDate)).length;
  if((extra.requireTime||sameDay>1)&&(!chosenTime||!times(text).includes(chosenTime)))return fail('er_consult_visit_time');
  // ASP.NET normal link, no arbitrary href invocation.
  const id=a.id.replace(/_/g,'$');if(!norm(a.getAttribute('href')).includes(`__doPostBack('${id}'`))return fail('er_consult_controls');
  const selected=click(a);return discover&&selected.ok?{...selected,date:chosenDate,time:chosenTime}:selected;
 }
 if(mode==='consult'){
  const b=byId('ctl00_PatientMenu1_btnConsult');if(!enabled(b)||b.type!=='submit'||norm(b.value)!=='會診')return fail('er_consult_controls');
  // Fresh native visit navigation is bound to a verified row. Check explicit
  // MRNs if present in its demographics (not free-text disease history).
  const basic=byId('TablePatientBasic');if(basic&&(denied(norm(basic.innerText))||explicit(basic.innerText).some(x=>x!==mrn)))return fail('er_consult_patient');
  return click(b);
 }
 if(mode==='list'||mode==='select'||mode==='read'){
  const links=[...document.querySelectorAll('a[id]')].filter(a=>enabled(a)&&/^NTUHWeb1_NotifyDrRecord_ctl\d+_SelectButton$/.test(a.id)&&norm(a.innerText)==='查詢');
  if(!links.length)return fail('er_consult_list');
  if(links.length>40||new Set(links.map(a=>a.id)).size!==links.length||links.some(a=>!a.closest('tr')))return fail('er_consult_list');
  if(links.some(a=>denied(norm(a.closest('tr').innerText))))return fail('er_consult_restricted');
  // Verify any explicit row MRN, never treat free-text note dates as visit dates.
  if(links.some(a=>explicit(a.closest('tr').innerText).some(x=>x!==mrn)))return fail('er_consult_patient');
  const ids=links.map(a=>a.id),signature=JSON.stringify(links.map(a=>[a.id,norm(a.closest('tr').innerText)]));
  if(mode==='list')return {ok:true,ids,signature};
  if(!Array.isArray(extra.ids)||JSON.stringify(ids)!==JSON.stringify(extra.ids)||signature!==extra.signature||!ids.includes(extra.id))return fail('er_consult_list_changed');
  if(mode==='select'){
   const a=byId(extra.id),target=extra.id.replace(/_/g,'$'),href=norm(a?.getAttribute('href'));
   if(!href.includes('WebForm_DoPostBackWithOptions')||!href.includes(`"${target}"`))return fail('er_consult_controls');
   return click(a);
  }
  const fields=[['text','NTUHWeb1_TextboxReplyContent','er_consult_text'],['diagnosis','NTUHWeb1_TextboxDiagnosis','er_consult_diagnosis'],['suggestion','NTUHWeb1_TextboxSuggestion','er_consult_suggestion']];
  const report={ok:true};
  for(const [key,id,code] of fields){
   const t=byId(id);if(!visible(t)||t.tagName!=='TEXTAREA'||!t.readOnly||document.querySelectorAll('[id="'+id+'"]').length!==1)return fail(code);
   const value=String(t.value??'');if(value.length>100000)return fail(code);
   if(denied(value.slice(0,200))||explicit(value).some(x=>x!==mrn))return fail('er_consult_patient');
   report[key]=value;
  }
  if(!fields.some(([key])=>report[key].trim()))return fail('er_consult_text');
  // Read the original consult request separately from the physician reply.
  // Missing request fields are distinguishable from a present, empty field.
  const requestFields=[['purpose','NTUHWeb1_TextboxMainPurpose','INPUT','er_consult_purpose'],['description','NTUHWeb1_TextboxDescription','TEXTAREA','er_consult_description']];
  for(const [key,id,tag,code] of requestFields){
   const t=byId(id);if(!t)continue;
   if(!visible(t)||t.tagName!==tag||(tag==='INPUT'&&t.type!=='text')||!t.readOnly||document.querySelectorAll('[id="'+id+'"]').length!==1)return fail(code);
   const value=String(t.value??'');if(value.length>100000)return fail(code);
   if(denied(value.slice(0,200))||explicit(value).some(x=>x!==mrn))return fail('er_consult_patient');
   report[key]=value;
  }
  if([...fields,...requestFields].reduce((n,[key])=>n+(report[key]??'').length,0)>100000)return fail('er_consult_size');
  // Metadata belongs to the selected report, not the ER visit or free-text notes.
  const labelText=id=>{const e=byId(id);return visible(e)&&document.querySelectorAll('[id="'+id+'"]').length===1?String(e.innerText??'').normalize('NFKC'):'';};
  const meta=labelText('NTUHWeb1_lblViewNOTResult'),reply=labelText('NTUHWeb1_lblPreviousReply');
  if(denied(meta+' '+reply))return fail('er_consult_restricted');
  if(explicit(meta+' '+reply).some(x=>x!==mrn))return fail('er_consult_patient');
  const timestamp=(text,label)=>{
   const re=new RegExp(label+'\\s*[:：]\\s*(\\d{4})[/-](\\d{1,2})[/-](\\d{1,2})[ \\t]+(\\d{1,2}):(\\d{2})(?::(\\d{2}))?(?![\\d:])','g');
   const hits=[...text.matchAll(re)];if(hits.length!==1)return '';
   const [,y,m,d,h,min,sec]=hits[0],day=`${y}-${m.padStart(2,'0')}-${d.padStart(2,'0')}`,dt=new Date(day+'T00:00:00Z');
   if(!Number.isFinite(dt.getTime())||dt.toISOString().slice(0,10)!==day||+h>23||+min>59||+(sec||0)>59)return '';
   return `${day} ${h.padStart(2,'0')}:${min}${sec?':'+sec:''}`;
  };
  const department=()=>{
   const hits=[...meta.matchAll(/被照會者\s*[:：]\s*([^\r\n]+)/g)];if(hits.length!==1)return '';
   let value='',depth=0;for(const c of hits[0][1]){if((c===','||c==='、'||c===';')&&depth===0)break;if(c==='(')depth++;if(c===')')depth--;if(depth<0)return '';value+=c;}
   value=value.trim();return depth===0&&value.length<=160&&/科|部|中心|醫療組|專責組/.test(value)?value:'';
  };
  if(meta||reply){
   report.department=department();
   report.requestTime=timestamp(meta,'照會申請時間');
   const previous=timestamp(reply,'回覆時間'),latest=timestamp(meta,'最新回覆更新時間');
   report.replyTime=previous||latest;
   report.replyTimeSource=previous?'reply':latest?'latestUpdate':'';
   // Keep only the serial for local duplicate detection; do not return names or IPs.
   const serials=[...meta.matchAll(/序號\s*[:：]\s*(\d{1,32})(?!\d)/g)];
   report.serial=serials.length===1?serials[0][1]:'';
  }
  return report;
 }
 return fail('er_consult_controls');
}
// Use the selected report serial when present; otherwise retain the conservative three-field check.
function erConsultEntry(result){return {purpose:result.purpose??null,description:result.description??null,text:result.text,diagnosis:result.diagnosis??'',suggestion:result.suggestion??'',department:result.department??'',requestTime:result.requestTime??'',replyTime:result.replyTime??'',replyTimeSource:result.replyTimeSource??'',serial:result.serial??''};}
function erConsultSame(a,b){if(a.serial&&b.serial)return a.serial===b.serial;return ['text','diagnosis','suggestion'].every(k=>(a[k]??'')===(b[k]??''));}
