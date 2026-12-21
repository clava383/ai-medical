/* V0.6: local, read-only HTML report parsing. No network calls or PDF access. */
(()=>{
'use strict';
const text=e=>String(e?.textContent??'').trim();
const date=s=>{const m=String(s??'').trim().match(/^(\d{4})[/-](\d{1,2})[/-](\d{1,2})(?:\s|T|$)/);if(!m)return null;const d=new Date(Date.UTC(+m[1],+m[2]-1,+m[3]));return d.getUTCFullYear()===+m[1]&&d.getUTCMonth()===+m[2]-1&&d.getUTCDate()===+m[3]?`${m[1]}-${m[2].padStart(2,'0')}-${m[3].padStart(2,'0')}`:null;};
const suffix=(root,s)=>root.querySelector(`[id$="_${s}"]`);
const field=(root,s)=>text(suffix(root,s));
const value=(root,s)=>String(root.querySelector(`textarea[id$="_${s}"]`)?.value??'').trim();
const rows=(table,part)=>[...table.querySelectorAll(`${part} > tr`)].filter(r=>r.closest('table')===table);
const cells=r=>[...r.cells];
const header=t=>[...t.querySelectorAll('thead th.Item')].filter(e=>e.closest('table')===t);
const context=t=>{const a=[];for(let e=t.parentElement;e;e=e.parentElement){if(e.tagName==='FIELDSET'){const h=e.querySelector(':scope > legend > h3');if(h)a.unshift(text(h));}}return a.join(' / ');};
const meta=e=>e?.getAttribute('title')?.trim()||'';
// Only normalize presentation differences, not test identity or organism number.
const label=s=>String(s||'').normalize('NFKC').replace(/\(\s*\*\s*\)\s*$/,'').replace(/\s+/g,' ').replace(/\s*#\s*(\d+)\s*$/,' #$1').trim();
const isolateNumber=s=>label(s).match(/#(\d+)$/)?.[1]||'';
function matchGroup(isolate,g){
 const name=label(text(g));
 // A header that gives only #N can be used within this single specimen table,
 // but never across specimens or across more than one candidate.
 let candidates=isolate.filter(x=>label(x.test)===name||(/^#\d+$/.test(name)&&isolateNumber(x.test)===isolateNumber(name)));
 const possible=candidates.slice();
 const ts=(g.getAttribute('agbdatetimetag')||'').split('_').pop()?.slice(0,16);
 if(ts&&candidates.length>1)candidates=candidates.filter(x=>reportTime(x.meta)===ts);
 return {candidates,possible};
}
function susceptibilityGroups(a){
 // Some templates render the culture label directly in the colspan=3 TH.
 // Include every such group in the first header row, in column order.
 const first=[...a.rows].find(r=>r.cells[0]?.tagName==='TH'&&r.cells.length>1&&r.closest('table')===a);
 const c=first?[...first.cells]:[];
 if(c.length>1&&c[0].colSpan===1&&c[0].rowSpan===2&&/^(Antibiotic|抗生素)$/i.test(text(c[0]))&&c.slice(1).every(e=>e.tagName==='TH'&&e.colSpan===3&&e.rowSpan===1&&text(e)))return c.slice(1).map(e=>e.querySelector('span[acmgrpseqno]')||e);
 return [...a.querySelectorAll('th span[acmgrpseqno]')].filter(e=>e.closest('table')===a);
}
const reportTime=s=>String(s||'').match(/報告時間\s*[:：]\s*(\d{4}[/-]\d{1,2}[/-]\d{1,2}\s+\d{1,2}:\d{2})/)?.[1]||'';
const section=(label,text)=>({label,text});
function parse(d,kind,mrn){
 const fail=code=>({ok:false,code});const records=[],warnings=[];
 // A different explicit MRN is fatal, not a missing MRN. Never inspect PDF viewer internals.
 for(const th of d.querySelectorAll('.patientInfo th, #TablePatientBasic th'))if(/^(病歷號(?:碼)?|MRN)\s*[:：]?$/i.test(text(th))){const id=text(th.nextElementSibling);if(/^\d+$/.test(id)&&id!==mrn)return fail('timeline_patient_mismatch');}
 const restriction=[...d.querySelectorAll('.patientInfo, #TablePatientBasic, .reportTitle')].some(n=>/限制查閱|禁止查閱/.test(text(n)));if(restriction)return fail('restricted');
 const warn=code=>{if(!warnings.includes(code))warnings.push(code);};
 const add=(type,day,key,sections)=>{if(!day){warn('exam_date_unknown');return;}records.push({type,date:day,key,sections});};
 if(kind==='Lab'){
  const tables=[...d.querySelectorAll('table.AccumulationSheet')];if(!tables.length)return fail('exam_template_unknown');
  for(const t of tables){const h=header(t),ctx=context(t);if(!h.length){warn('exam_lab_layout');continue;}
   if(t.classList.contains('BacteriaSheet')||t.classList.contains('LabBactericalBlock')){
    const prev=t.previousElementSibling;const sample=prev?.classList.contains('LoInDateNo')?text(prev):'';const isolate=[];
    for(const r of rows(t,'tbody')){const c=cells(r);if(c.length!==h.length+1||c.some(e=>e.colSpan!==1||e.rowSpan!==1)){warn('exam_lab_layout');continue;}
     for(let i=0;i<h.length;i++){const v=c[i+1].querySelector('span')||c[i+1],result=text(v);if(!result)continue;const stamp=text(h[i]),day=date(stamp),test=text(c[0]),m=meta(v),spec=h[i].querySelector('span')?.getAttribute('title')||sample;const entry={type:'Culture',date:day,key:spec?JSON.stringify([ctx,sample,spec,stamp,test,result,m]):'',sections:[section('Culture',`${ctx}${sample?'\n'+sample:''}\n${stamp} | ${test}: ${result}${m?'\n'+m:''}`)]};if(!day){warn('exam_date_unknown');continue;}isolate.push({entry,test,meta:m});}
    }
    // Absence of a susceptibility group for an isolate is not a linking error.
    // Never use position or a different specimen to fill in missing susceptibility.
    const uncertain=new Set();
    for(let a=t.nextElementSibling;a?.matches('table.labAntiBiotic');a=a.nextElementSibling){
     const groups=susceptibilityGroups(a);const ar=rows(a,'tbody');
     if(!groups.length){warn('exam_anti_unlinked');isolate.forEach(x=>uncertain.add(x));continue;}
     const expected=1+groups.length*3;
     const results=groups.map(()=>[]);let invalid=false;
     for(const row of ar){const c=cells(row);if(c[0]?.tagName!=='TD'||c.length===1)continue;if(c.length!==expected||c.some(e=>e.tagName!=='TD'||e.colSpan!==1||e.rowSpan!==1)){invalid=true;continue;}
      groups.forEach((_,i)=>{const v=c.slice(1+i*3,4+i*3).map(text);if(v.some(Boolean))results[i].push(`${text(c[0])} | ${v[0]||'—'} | ${v[1]||'—'} | ${v[2]||'—'}`);});}
     if(invalid){warn('exam_anti_layout');isolate.forEach(x=>uncertain.add(x));}
     groups.forEach((g,i)=>{if(!results[i].length)return;const {candidates,possible}=matchGroup(isolate,g);
      const s=section('Antibiotic susceptibility',`${text(g)}\nAntibiotic | S/I/R | MIC (ug/mL) | Note\n${results[i].join('\n')}`);
      if(candidates.length===1)candidates[0].entry.sections.push(s);else{
       warn('exam_anti_unlinked');const numbered=isolateNumber(text(g));const affected=possible.length?possible:numbered?isolate.filter(x=>isolateNumber(x.test)===numbered):isolate;
       affected.forEach(x=>uncertain.add(x));const days=[...new Set(isolate.map(x=>x.entry.date))];if(days.length===1)add('Culture',days[0],'',[section('Unlinked susceptibility (人工核對)',`${ctx}\n${s.text}`)]);
      }
     });
    }
    for(const x of isolate){
     if(!x.entry.sections.some(s=>s.label==='Antibiotic susceptibility'))x.entry.sections.push(section('Antibiotic susceptibility',uncertain.has(x)?'藥敏對應未確認，請人工核對。':'沒藥敏（此報告未提供該菌株的藥敏結果）'));
     records.push(x.entry);
    }
   }else{
    for(const r of rows(t,'tbody')){const c=cells(r);if(c.length!==h.length+1||c.some(e=>e.colSpan!==1||e.rowSpan!==1)){warn('exam_lab_layout');continue;}
     const stamp=text(c[0]),day=date(stamp),spec=c[0].querySelector('span')?.getAttribute('title')||'';
     for(let i=0;i<h.length;i++){const e=c[i+1].querySelector('span')||c[i+1],result=text(e);if(!result)continue;const test=text(h[i]),m=meta(e),flag=[...e.classList].find(x=>['normal','over','below','unknown'].includes(x))||'';if(!test){warn('exam_lab_layout');continue;}
      add('Lab',day,spec?JSON.stringify([ctx,spec,stamp,test,result,m,flag]):'',[section('Lab',`${ctx}\n${stamp} | ${test}: ${result}${flag?' ['+flag+']':''}${m?'\n'+m:''}`)]);
     }
    }
   }
  }
  // Surface an antibiotic table not adjacent to a recognized culture instead of silently dropping it.
  for(const a of d.querySelectorAll('table.labAntiBiotic')){let p=a.previousElementSibling;while(p?.matches('table.labAntiBiotic'))p=p.previousElementSibling;if(!p?.matches('table.BacteriaSheet,table.LabBactericalBlock'))warn('exam_anti_unlinked');}
 }else if(kind==='Imaging'||kind==='Pathology'){
  for(const t of d.querySelectorAll('table[id$="_tblDisplay"]')){
   if(kind==='Imaging'&&suffix(t,'lblExamDate')&&suffix(t,'lblOrderDesc')){
    const stamp=field(t,'lblExamDate'),day=date(stamp),name=field(t,'lblOrderDesc'),id=field(t,'lblOldAccessNo'),version=field(t,'lblFormalVersion'),status=field(t,'lblStatus'),report=field(t,'lblReportDate'),find=value(t,'TextBox1'),imp=value(t,'TextBox2'),time=suffix(t,'lblExamDate')?.parentElement?.getAttribute('title')||'';
    if(!name){warn('exam_template_unknown');continue;}if(!find&&!imp&&!/待判讀|未完成|處理中/.test(status))warn('exam_report_empty');
    add(kind,day,id?JSON.stringify([id,version,stamp,name,status,find,imp,report]):'',[section(name,`Exam: ${stamp}${time?' '+time:''}\nStatus: ${status||'未標示'}${version?' | Version: '+version:''}${report?'\nReport date: '+report:''}${find?'\nFindings:\n'+find:''}${imp?'\nImpression:\n'+imp:''}${!find&&!imp?'\n（無報告文字）':''}`)]);
   }else if(kind==='Pathology'&&suffix(t,'lblPathCode')&&suffix(t,'lblSpecimenGetDate')){
    const stamp=field(t,'lblSpecimenGetDate'),day=date(stamp),id=field(t,'lblPathCode'),report=field(t,'lblReportDate'),tissue=field(t,'lblTissue'),clinical=field(t,'lblBedDiagnosis'),spec=field(t,'lblSpecimenCode'),mal=field(t,'lblMalignancy'),status=field(t,'lblAlertMessage'),body=value(t,'TextBox2');
    if(!body&&!status)warn('exam_report_empty');add(kind,day,id?JSON.stringify([id,stamp,report,tissue,clinical,spec,mal,status,body]):'',[section('Pathology',`Received: ${stamp}${report?'\nReport date: '+report:''}\nSpecimen: ${spec}\nTissue: ${tissue}\nClinical diagnosis: ${clinical}${mal?'\n'+mal:''}${status?'\nStatus: '+status:''}\nReport:\n${body||'（尚無報告文字）'}`)]);
   }
  }
  if(!records.length&&!warnings.length)return fail('exam_template_unknown');
 }else return fail('exam_template_unknown');
 return records.length||warnings.length?{ok:true,examinations:records,warnings}:fail('exam_report_empty');
}
async function read(origin,mrn,index){
 const fail=code=>({ok:false,code});if(location.origin!==origin)return fail('origin');const state=globalThis.__clinicalTimeline040,item=state?.items[index];if(!item||!['Lab','Imaging','Pathology'].includes(item.type))return fail('timeline_event');if(state.mrn!==mrn)return fail('timeline_patient_mismatch');
 const current=state.collect();let el=current.some(x=>x.el===item.el&&x.signature===item.signature)?item.el:null;if(!el){const matches=current.filter(x=>x.signature===item.signature);if(matches.length!==1)return fail('timeline_event_ambiguous');el=matches[0].el;}
 // Only the same-origin frame already displayed by the authorized Portal. No URL construction, fetching or PDF bypass.
 function snapshot(){try{const f=document.getElementById('iframe1'),d=f?.contentDocument;if(!d||d.location.origin!==origin||d.readyState!=='complete')return null;const body=d.body;if(!body)return null;const marker=item.type==='Lab'?'table.AccumulationSheet':item.type==='Imaging'?'[id$="_lblExamDate"]':'[id$="_lblPathCode"]';const root=body.querySelector(marker);const fingerprint=body.innerText+'\n'+[...body.querySelectorAll('textarea')].map(x=>x.value).join('\n');return {d,body,root,fingerprint};}catch{return null;}}
 const before=snapshot();let prior=null,stable=0;el.click();const until=Date.now()+15000;
 while(Date.now()<until){await new Promise(r=>setTimeout(r,250));const f=snapshot();if(!f||!f.root)continue;if(before&&f.d===before.d&&f.body===before.body&&f.fingerprint===before.fingerprint)continue;const same=prior&&prior.d===f.d&&prior.fingerprint===f.fingerprint;stable=same?stable+1:0;prior=f;if(stable>=2)return parse(f.d,item.type,mrn);}
 return fail('exam_record_timeout');
}
globalThis.__clinicalExamination060={parse,read};
})();
