/* Read only a newly displayed ordinary Portal PDF URL, using existing origin permissions.
 * Never access chrome-extension viewer internals, original-url, hidden endpoints, or modify protection. */
async function readPDFSource(origin,mrn,index,expectedDate="",allowPDF=true){
 const fail=code=>({ok:false,code});
 if(location.origin!==origin)return fail('origin');
 const state=globalThis.__clinicalTimeline040,item=state?.items[index];
 if(!item||!['PDF','Treatment'].includes(item.type))return fail('timeline_event');
 if(state.mrn!==mrn)return fail('timeline_patient_mismatch');
 const headers=(document.body?.innerText||'').normalize('NFKC').split(/\r?\n/).slice(0,15).map(s=>s.replace(/(?:\[\s*禁\s*\]|【\s*禁\s*】|\(\s*禁\s*\))/g,'').trim()).filter(x=>/\([^()]*\)\s*\d{1,32}\s*$/.test(x));
 if(headers.length!==1||headers[0].match(/\)\s*(\d{1,32})\s*$/)?.[1]!==mrn)return fail('timeline_patient_mismatch');
 if(/禁止|限制查閱/.test(headers[0]))return fail('restricted');
 const current=state.collect();let el=current.some(x=>x.el===item.el&&x.signature===item.signature)?item.el:null;
 if(!el){const matches=current.filter(x=>x.signature===item.signature);if(matches.length!==1)return fail('timeline_event_ambiguous');el=matches[0].el;}
 const label=el.querySelector('.vis-item-content')?.textContent.trim()||'';
 const treatmentCode=({'外':'A00015','放':'A00067','化':'A00266'})[label];
 if(item.type==='Treatment'&&!treatmentCode&&label!=='導')return fail('timeline_event');
 if(item.type==='PDF'&&!['電','鏡','超'].includes(label))return fail('timeline_event');
 const visible=e=>{if(!e||!e.getClientRects().length)return false;const r=e.getBoundingClientRect(),style=e.ownerDocument.defaultView.getComputedStyle(e);return r.width>0&&r.height>0&&style.visibility==='visible'&&style.display!=='none'&&style.opacity!=='0';};
 const allowed=(s,base)=>{if(!s)return null;try{const u=new URL(s,base);if(u.origin!==origin||u.protocol!=='https:'||u.username||u.password)return null;const path=u.pathname.toLowerCase();
 const regular=path==='/webapplication/electronicmedicalreportviewer/externalpage/encryptpdffilepage.aspx'&&(item.type==='PDF'||label==='導');
 const treatment=!!treatmentCode&&path==='/webapplication/otherindependentproj/patientbasicinfoedit/simpleinfoshowusingplaceholder.aspx'&&u.searchParams.getAll('Func').length===1&&u.searchParams.get('Func')==='EMRRecordSeries'&&u.searchParams.getAll('EMRRecord').length===1&&u.searchParams.get('EMRRecord')===treatmentCode&&u.searchParams.getAll('EMRIDSE').length===1&&/^\d+$/.test(u.searchParams.get('EMRIDSE')||'');
 if(regular||treatment){u.hash='';return u.href;}}catch{}return null;};
 // Radiotherapy has both a PDF assessment and a normal HTML course summary.
 // Read only the active, visible summary in the current report document.
 const isRT=item.type==='Treatment'&&label==='放';
 const clean=e=>String(e?.textContent??'').trim();
 const rtDate=v=>{const m=String(v||'').match(/^(?:起:|迄:)?\s*(\d{4})[/-](\d{1,2})[/-](\d{1,2})(?:\s|$)/);if(!m)return '';const d=new Date(Date.UTC(+m[1],+m[2]-1,+m[3]));return d.getUTCFullYear()===+m[1]&&d.getUTCMonth()===+m[2]-1&&d.getUTCDate()===+m[3]?`${m[1]}-${m[2].padStart(2,'0')}-${m[3].padStart(2,'0')}`:'';};
 const token=()=>el===item.el&&item.pdfToken&&el.getAttribute('data-clinical-pdf-event-v067')===item.pdfToken?item.pdfToken:'';
 const headerCheck=()=>{const h=(document.body?.innerText||'').normalize('NFKC').split(/\r?\n/).slice(0,15).map(s=>s.replace(/(?:\[\s*禁\s*\]|【\s*禁\s*】|\(\s*禁\s*\))/g,'').trim()).filter(x=>/\([^()]*\)\s*\d{1,32}\s*$/.test(x));return h.length!==1||h[0].match(/\)\s*(\d{1,32})\s*$/)?.[1]!==mrn?'timeline_patient_mismatch':/禁止|限制查閱/.test(h[0])?'restricted':'';};
 function rtSnapshot(d){
  if(!isRT||!d.querySelectorAll)return [];
  return [...d.querySelectorAll('.reportContent.tabFocus')].filter(r=>visible(r)&&/^(放射記錄摘要報告|放射紀錄摘要報告)$/.test(clean(r.querySelector?.('.reportTitle')))).map(root=>({d,root,fingerprint:clean(root.querySelector('.reportTitle'))+'\n'+String(root.innerText||'')+'\n'+[...root.querySelectorAll('select[id$="_ddlGroupReports"]')].map(e=>e.value).join('\n')}));
 }
 function parseRT(root){
  const one=(r,sel)=>{const a=[...r.querySelectorAll(sel)];return a.length===1?a[0]:null;};
  const get=(r,name)=>clean(one(r,`[id$="_${name}"]`));
  const ids=[...root.querySelectorAll('.patientInfo th')].filter(e=>/^病歷號(?:碼)?$/.test(clean(e))).map(e=>clean(e.nextElementSibling));
  if(ids.some(x=>/^\d+$/.test(x)&&x!==mrn))return fail('timeline_patient_mismatch');
  if(ids.length!==1||ids[0]!==mrn)return fail('rt_identity');
  if(/禁止查閱|限制查閱|無權限查閱|Access denied/i.test(root.querySelector('.patientInfo')?.innerText||''))return fail('restricted');
  const stage=get(root,'lblTherapyStage'),start=rtDate(get(root,'lblMaxStageStartDate')),end=rtDate(get(root,'lblMaxStageEndDate'));
  const select=one(root,'select[id$="_ddlGroupReports"]'),selected=select?.selectedOptions?.[0];
  const selectedText=clean(selected),selectedDate=rtDate(selectedText),selectedStage=selectedText.match(/療程\s*(\d+)\s*$/)?.[1];
  if(!/^\d+$/.test(stage)||!start||!end||end<start||!selectedDate||stage!==selectedStage)return fail('rt_course_unknown');
  // A grouped report may default to another course. Do not silently assign its
  // content to the clicked event or enumerate older dropdown options.
  if(expectedDate&&token()&&expectedDate!==selectedDate&&(expectedDate<start||expectedDate>end))return fail('rt_course_mismatch');
  const table=one(root,'table[id$="_grvwReport"]');if(!table)return fail('rt_template');
  const fields=[['序號','lblSequenceNo'],['部位','lblBodyPart'],['治療方式','lblTherapyWay'],['放射能量','lblTherapyEnergy'],['治療次數','lblTherapyTime'],['總劑量','lblTotalDose'],['開始日期','lblStartDate'],['結束日期','lblEndDate'],['療程日數','lblTherapyDays'],['備註','lblBodyPartNote'],['部位(二)','lblBodyPart2'],['部位屬性','lblPartProperty']];
  const detail=[...table.rows].filter(r=>r.querySelector('[id$="_lblSequenceNo"]'));
  if(!detail.length||detail.length>200||detail.some(r=>fields.some(([,k])=>!one(r,`[id$="_${k}"]`))))return fail('rt_template');
  // The surrounding course table uses normal row headings and data cells.
  const stageNode=one(root,'[id$="_lblTherapyStage"]'),courseTable=stageNode?.closest('table');
  const rows=courseTable?[...courseTable.rows]:[];
  const rowPair=(first,labels,omit=[])=>{const i=rows.findIndex(r=>[...r.cells].some(c=>c.tagName==='TH'&&clean(c)===first));if(i<0||!rows[i+1])return null;const h=[...rows[i].cells].filter(c=>c.tagName==='TH'&&labels.includes(clean(c))),v=[...rows[i+1].cells];if(h.length!==v.length)return null;return h.map((c,j)=>[clean(c),clean(v[j])]).filter(([k])=>!omit.includes(k));};
  const diag=rowPair('ICD9診斷',['ICD9診斷','其他診斷','備註','治療目的']);
  const course=rowPair('開始日期',['開始日期','結束日期','療程日數','主治醫師','完成治療','併發症'],['主治醫師']);
  if(!diag||!course)return fail('rt_template');
  const lines=[`療程：${stage}`,...diag.map(([k,v])=>`${k}：${v||'（原欄位空白）'}`),...course.map(([k,v])=>`${k}：${v||'（原欄位空白）'}`),'','[部位資訊]'];
  for(const row of detail){lines.push(fields.map(([k,id])=>`${k}：${get(row,id)||'（原欄位空白）'}`).join('｜'));}
  const text=lines.join('\n');if(text.length>100000)return fail('pdf_text_limit');
  return {ok:true,html:true,title:'放射記錄摘要報告（HTML）',text,date:expectedDate&&token()?expectedDate:start,courseStart:start,courseEnd:end,pdfToken:token()};
 }
 // The outer SingleMedicalReport is normal HTML. Its child iframe can already expose
 // the normal PDF source while the outer document is still interactive/loading.
 // Inspect only accessible same-origin HTML, not the browser PDF viewer internals.
 function inspect(){const root=document.getElementById('iframe1'),found=new Set(),all=new Set(),seen=new Set();let accessible=false;const rt=[];
  function visit(el,depth,parentVisible){if(depth>3)return;const shown=parentVisible&&visible(el);const u=allowed(el.getAttribute('src')||el.getAttribute('data'),el.ownerDocument.baseURI);if(u){all.add(u);if(shown)found.add(u);return;}
   if(el.tagName!=='IFRAME')return;try{const d=el.contentDocument;if(!d||seen.has(d)||d.location.origin!==origin||d.contentType!=='text/html')return;seen.add(d);if(depth===0)accessible=true;
    if(shown)rt.push(...rtSnapshot(d));
    for(const n of d.querySelectorAll('iframe,embed[type="application/pdf"],object[type="application/pdf"]'))visit(n,depth+1,shown);
   }catch{}
  }if(root)visit(root,0,true);return {found:[...found],all:[...all],accessible,rt};}
 const initial=inspect(),before=new Set(initial.all);el.click();let candidate=null,stable=0,observed={accessible:false,hidden:false,stale:false,ambiguous:false};let htmlPrior=null,htmlStable=0,htmlSeen=false;const end=Date.now()+16000;
 while(Date.now()<end){await new Promise(r=>setTimeout(r,350));const snap=inspect();observed.accessible||=snap.accessible;const options=snap.found.filter(u=>!before.has(u));observed.hidden||=snap.all.some(u=>!before.has(u)&&!snap.found.includes(u));observed.stale||=snap.found.some(u=>before.has(u));observed.ambiguous||=options.length>1;
  const fresh=snap.rt.filter(x=>!initial.rt.some(b=>b.d===x.d&&b.root===x.root&&b.fingerprint===x.fingerprint));
  if(snap.rt.length)htmlSeen=true;
  if(fresh.length===1&&snap.rt.length===1&&options.length===0&&snap.found.length===0){
   const x=fresh[0];htmlStable=htmlPrior&&htmlPrior.d===x.d&&htmlPrior.root===x.root&&htmlPrior.fingerprint===x.fingerprint?htmlStable+1:0;htmlPrior=x;
   if(htmlStable>=2){const bad=headerCheck();if(bad)return fail(bad);return parseRT(x.root);}
  }else{htmlPrior=null;htmlStable=0;}
  if(snap.rt.length&&options.length){candidate=null;stable=0;continue;}
  if(options.length!==1||snap.found.length!==1){candidate=null;stable=0;continue;}stable=options[0]===candidate?stable+1:0;candidate=options[0];if(stable>=2)break;}
 if(stable<2||!candidate)return fail(htmlSeen?'rt_source_stale':observed.ambiguous?'pdf_source_ambiguous':observed.hidden?'pdf_source_hidden':observed.stale?'pdf_source_stale':!observed.accessible?'pdf_report_frame_unavailable':'pdf_viewer_unavailable');
 // Do not reuse a stale or no-longer-visible source if the page changed during polling.
 const final=inspect();if(final.found.length!==1||final.found[0]!==candidate)return fail('pdf_source_stale');
 const finalHeaders=(document.body?.innerText||'').normalize('NFKC').split(/\r?\n/).slice(0,15).map(s=>s.replace(/(?:\[\s*禁\s*\]|【\s*禁\s*】|\(\s*禁\s*\))/g,'').trim()).filter(x=>/\([^()]*\)\s*\d{1,32}\s*$/.test(x));
 if(finalHeaders.length!==1||finalHeaders[0].match(/\)\s*(\d{1,32})\s*$/)?.[1]!==mrn)return fail('timeline_patient_mismatch');
 if(/禁止|限制查閱/.test(finalHeaders[0]))return fail('restricted');
 if(!allowPDF)return fail('pdf_engine_missing');
 // Follow the server's ordinary same-origin redirect only. No alternate URL, auth token, or policy bypass.
 const controller=new AbortController(),timer=setTimeout(()=>controller.abort(),12000);let reader;
 try{const response=await fetch(candidate,{mode:'same-origin',credentials:'same-origin',redirect:'follow',cache:'no-store',signal:controller.signal});
  // Reject a final URL outside the already approved PDF endpoint before reading the body.
  if(!response.url||!allowed(response.url,candidate))return fail('pdf_redirect_destination');
  if(treatmentCode&&new URL(response.url).searchParams.get('EMRIDSE')!==new URL(candidate).searchParams.get('EMRIDSE'))return fail('pdf_redirect_destination');
  if(!response.ok){const status=response.status;return fail(Number.isInteger(status)&&status>=100&&status<=599?'pdf_http_'+status:'pdf_http_unknown');}
  const mime=(response.headers.get('content-type')||'').split(';')[0].trim().toLowerCase();
  if(!/^application\/pdf(?:\s*;|$)/i.test(response.headers.get('content-type')||''))return fail(mime==='text/html'?'pdf_response_html':mime==='application/octet-stream'?'pdf_response_binary':mime?'pdf_response_other':'pdf_response_no_type');
  const max=8*1024*1024;if(Number(response.headers.get('content-length'))>max)return fail('pdf_byte_limit');if(!response.body)return fail('pdf_body_missing');
  reader=response.body.getReader();const chunks=[];let size=0;while(true){const {value,done}=await reader.read();if(done)break;size+=value.length;if(size>max){await reader.cancel();return fail('pdf_byte_limit');}chunks.push(value);}
  const bytes=new Uint8Array(size);let offset=0;for(const c of chunks){bytes.set(c,offset);offset+=c.length;}if(new TextDecoder().decode(bytes.slice(0,5))!=='%PDF-')return fail('pdf_signature');
  // Chrome extension messaging uses JSON. Return base64, not any report URL or session ID.
  let s='';for(let i=0;i<bytes.length;i+=16384)s+=String.fromCharCode(...bytes.subarray(i,i+16384));return {ok:true,base64:btoa(s),label,pdfToken:el===item.el&&item.pdfToken&&el.getAttribute('data-clinical-pdf-event-v067')===item.pdfToken?item.pdfToken:''};
 }catch(e){return fail(controller.signal.aborted||e?.name==='AbortError'?'pdf_request_timeout':'pdf_request_failed');}finally{clearTimeout(timer);try{await reader?.cancel();}catch{}}
}
