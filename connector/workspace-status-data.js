// Only diagnostic metadata leaves the Preview's in-memory job, and only to the bound Workspace document.
function workspaceStatusJob(previews, sender, msg) {
 for (const [jobId, job] of previews) {
  const c=job.importContext;
  if(!job.cancelled && c && c.workspaceTabId===sender.tab?.id && c.workspaceDocumentId===sender.documentId && c.caseId && c.caseId===msg.caseId && c.mrn===msg.mrn && (!msg.since || c.startedAt>=msg.since)) return {jobId,job};
 }
 return null;
}
function workspaceStatusSnapshot(j){
 const numeric=o=>Object.fromEntries(Object.entries(o||{}).filter(([k,v])=>/^[A-Za-z]+$/.test(k)&&Number.isSafeInteger(v)&&v>=0));
 const code=x=>typeof x==='string'&&/^[a-z][a-z0-9_]{0,100}$/.test(x)?x:'unknown';
 const errors=(j.errors||[]).map(e=>({code:code(e.code),...(Number.isSafeInteger(e.index)&&e.index>0?{index:e.index}:{}),...(typeof e.type==='string'&&/^[A-Za-z]+$/.test(e.type)?{type:e.type}:{})}));
 const exams=j.examinations||[], consult=j.erConsult;
 return {ok:true,status:j.status,stage:j.stage,total:j.total,done:j.done,refresh:!!j.importContext?.refresh,
  startedAt:j.importContext?.startedAt,autoAdmission:!!j.autoAdmission,ongoingExcluded:j.ongoingExcluded||0,counts:numeric(j.counts),read:numeric(j.read),raw:numeric(j.raw),skipped:numeric(j.skipped),outside:numeric(j.outside),accepted:numeric(j.accepted),examResults:numeric(j.examResults),examOutside:numeric(j.examOutside),unknown:numeric(j.unknown),hintKnown:numeric(j.hintKnown),protectedDates:numeric(j.protectedDates),deferredPDF:j.deferredPDF||0,errors,
  partialPDF:exams.filter(x=>['PDF','Treatment'].includes(x.type)&&x.sections?.some(s=>s.label==='擷取範圍（部分報告）')).length,
  undatedPDF:exams.filter(x=>x.type==='PDF'&&x.date==='').length,undatedTreatment:exams.filter(x=>x.type==='Treatment'&&x.date==='').length,
  consult:consult?{status:code(consult.status),count:consult.entries?.length||0,returnWard:code(consult.returnWard),returnCode:code(consult.returnCode),code:code(consult.code)}:null,
  cacheUnavailable:!!j.cacheUnavailable,importing:!!j.importing,importSubmitted:!!j.importSubmitted,importVerified:!!j.importVerified,importOutcome:j.importOutcome?code(j.importOutcome):null};
}
