// Pure local mapping: preserve original record text, never invent a clinical fact.
function admissionERChief(records,admissionDate){
 if(!/^\d{4}-\d{2}-\d{2}$/.test(admissionDate||''))return '';
 const ers=(records||[]).filter(r=>r.type==='ER'&&r.date<=admissionDate).sort((a,b)=>b.date.localeCompare(a.date));
 if(!ers.length||ers[1]?.date===ers[0].date)return '';
 const r=ers[0], sections=r.sections||[];
 // Require a documented disposition/transfer, not merely an admission order or a recent ER visit.
 const transfer=/(?:轉住院|急診轉住院|收住院|轉入病房|轉送病房|轉病房|已住院|已入院|入病房|admitted\s+to\s+(?:the\s+)?(?:ward|hospital|ICU)|transferred\s+to\s+(?:the\s+)?(?:ward|ICU)|(?:disposition|處置結果|離部去向|離部動向|去向|轉歸|轉出方式|動向)\s*[:：]?\s*(?:住院|入院|admission|admitted)|(?:住院|入院)\s*[:：]?\s*(?:已完成|完成))/iu;
 const disposition=sections.filter(s=>['Patient account','Triage','Patient movement'].includes(s.label));
 const confirmed=disposition.some(s=>{
  const text=String(s.text||'').normalize('NFKC');
  // Only lines with affirmative transfer/disposition evidence; do not treat recommendations or denials as transfer.
  return text.split(/\n|[;；]/).some(line=>{
   if(!transfer.test(line)||/(?:不住院|未住院|拒絕住院|建議住院|預計住院|待住院|擬住院|可能住院|需要住院|需住院|安排住院|要求住院|等候住院|考慮住院|consider admission|planned admission|recommend(?:ed)? admission|refus|declin)/iu.test(line))return false;
   const days=[...line.matchAll(/(\d{4})[/-](\d{1,2})[/-](\d{1,2})/g)].map(m=>m[1]+'-'+m[2].padStart(2,'0')+'-'+m[3].padStart(2,'0'));
   return days.includes(admissionDate)||(!days.length&&r.date===admissionDate);
  });
 });
 if(!confirmed)return '';
 const chiefs=[...new Set(sections.filter(s=>s.label==='Chief complaint').map(s=>String(s.text||'').trim()).filter(Boolean))];
 return chiefs.length===1&&chiefs[0].length<=2000?chiefs[0]:'';
}
function mapRecords(records,examinations=[],consult=null,currentAdmissionDate=''){
 const counts={Admission:0,OPD:0,ER:0},recordsOut={},groups={Admission:[],OPD:[],ER:[]};
 for(const r of records||[]){if(!Object.hasOwn(groups,r.type)||!Array.isArray(r.sections)||!r.sections.length)continue;groups[r.type].push(r);}
 const render=r=>[r.type==='Admission'?`=== Admission ${r.admit} → ${r.discharge} ===`:`=== ${r.type} ${r.date} ===`,...r.sections.map(s=>`${s.label}\n${s.text}`)].join('\n');
 const keys={Admission:'history_text',OPD:'outpatient_notes',ER:'emergency_notes'};
 for(const type of Object.keys(groups)){const g=groups[type];g.sort((a,b)=>type==='Admission'?b.discharge.localeCompare(a.discharge)||b.admit.localeCompare(a.admit):a.date.localeCompare(b.date));counts[type]=g.length;if(g.length)recordsOut[keys[type]]=g.map(render).join('\n\n');}
 // A tie across different extracted records is deliberately ambiguous.
 const a=groups.Admission;const latest=a.length&&(!a[1]||a[0].discharge!==a[1].discharge)&&a[0].sections.filter(x=>x.label==='出院病摘').length===1?render(a[0]):'';
 const examNames={Lab:'LAB',Culture:'Culture / Antibiotic susceptibility',Imaging:'Imaging',Pathology:'Pathology',PDF:'PDF report (automatic / manual copy)'};
 const examCounts={Lab:0,Culture:0,Imaging:0,Pathology:0,PDF:0};const examBlocks=[];
 for(const [type,name] of Object.entries(examNames)){
  const list=examinations.filter(r=>r.type===type&&(/^\d{4}-\d{2}-\d{2}$/.test(r.date)||(type==='PDF'&&r.date===''))&&Array.isArray(r.sections)&&r.sections.length).sort((a,b)=>(a.date||'9999-99-99').localeCompare(b.date||'9999-99-99'));
  examCounts[type]=list.length;if(!list.length)continue;
  const lines=[`[${name}]`];let day=null;for(const r of list){if(r.date!==day){day=r.date;lines.push(`\n${day||'日期未確認（PDF；未能套用日期篩選）'}`);}for(const s of r.sections)lines.push(`${s.label}\n${s.text}`);}examBlocks.push(lines.join('\n'));
 }
 if(examBlocks.length)recordsOut.labs=examBlocks.join('\n\n');
 // Treatment is a separate field; preserve dates/times, source and partial-report annotations.
 const treatments=examinations.filter(r=>r.type==='Treatment'&&(r.date===''||/^\d{4}-\d{2}-\d{2}$/.test(r.date))&&Array.isArray(r.sections)&&r.sections.length).sort((a,b)=>(a.date||'9999-99-99').localeCompare(b.date||'9999-99-99')||(a.time||'').localeCompare(b.time||''));
 if(treatments.length)recordsOut.treatment_records=treatments.map(r=>[ `=== ${r.date?(r.date+(/^([01]\d|2[0-3]):[0-5]\d:[0-5]\d$/.test(r.time||'')?' '+r.time:'')):'日期未確認（未能套用日期篩選）'} ===`,...r.sections.map(s=>`${s.label}\n${s.text}`)].join('\n')).join('\n\n');
 // Consultation text is imported only after a successful complete read of the latest verified visit.
 const cs=consult?.status==='done'&&Array.isArray(consult.entries)?consult.entries.slice():[];
 cs.sort((a,b)=>(a.requestTime||'9999').localeCompare(b.requestTime||'9999'));
 if(cs.length)recordsOut.consult_notes=[`=== ER Consultation｜急診 ${consult.date}${consult.time?' '+consult.time:''} ===`,...cs.map((e,i)=>[
  `照會 ${e.department||'科部未確認'}｜第 ${i+1} 筆`,
  `照會時間：${e.requestTime||'未確認'}`,`回覆時間：${e.replyTime||'未確認／未提供'}${e.replyTimeSource==='latestUpdate'?'（最新回覆更新時間）':''}`,
  ...[['照會主旨','purpose'],['照會內容','description'],['病情描述','text'],['診斷','diagnosis'],['建議事項','suggestion']].map(([label,k])=>`[${label}]\n${e[k]==null?'（未取得此欄位）':e[k].trim()?e[k]:'（原欄位空白）'}`)
 ].join('\n'))].join('\n\n');
 if(/^\d{4}-\d{2}-\d{2}$/.test(currentAdmissionDate||'')){
  recordsOut.admission_date=currentAdmissionDate.replaceAll('-','/');
  const chief=admissionERChief(records,currentAdmissionDate);
  if(chief)recordsOut.er_admission_chief=chief;
 }
 return {records:recordsOut,counts,latestAdmission:latest,examCounts,treatmentCount:treatments.length,consultCount:cs.length};
}
