// Only the registered Workspace document and the Case created for this job are eligible.
function workspaceImportTarget(origin,mrn,expectedId,rawPayload,startedAt,mode="stage",refresh=false,manualInitial=false){
 const fail=code=>({ok:false,code});
 if(location.origin!==origin||document.title.trim()!=='Clinical AI Workspace')return fail('import_access');
 if(document.getElementById('his-v05-approval')?.dataset.enabled!=='1')return fail('import_disabled');
 const app=document.getElementById('clinical-workspace-panel');if(app&&(app.hidden||getComputedStyle(app).display==='none'))return fail('import_case');
 const field=id=>{const root=document.getElementById(id);if(!root)return null;const list=[...(root.matches('textarea,input[type=text]')?[root]:[]),...root.querySelectorAll('textarea,input[type=text]')];return list.length===1?list[0]:null;};
 const summary=document.getElementById('his-current-case');const values={};
 for(const li of summary?.querySelectorAll('li')||[]){const k=li.querySelector('strong');if(k)values[k.textContent.trim()]=li.textContent.trim().slice(k.textContent.length).trim();}
 const current=values['Case ID:'];const currentMrn=values['病歷號 MRN:'];
 if(!/^[0-9a-f-]{36}$/i.test(current||'')||!/^\d{1,32}$/.test(currentMrn||'')||values['Status:']!=='Active')return fail('import_case');
 const approval=document.getElementById('his-v05-approval');
 const captureState=values['Portal 擷取狀態:'];
 if(mode==='capture-probe'){
  if(approval?.dataset.manualCapture!=='1'||!['待首次擷取','已擷取'].includes(captureState))return fail('import_capture_version');
  if((mrn!==null&&currentMrn!==mrn)||(expectedId&&current!==expectedId))return fail('import_case');
  return {ok:true,caseId:current,mrn:currentMrn,refresh:captureState==='已擷取'};
 }
 if(manualInitial){
  if(refresh||approval?.dataset.manualCapture!=='1'||!expectedId||current!==expectedId||currentMrn!==mrn)return fail('import_case');
  if(captureState!=='待首次擷取'&&!(['verify','preview'].includes(mode)&&captureState==='已擷取'))return fail('import_capture_state');
 }else if(refresh){
  if(document.getElementById('his-v05-approval')?.dataset.refresh!=='1')return fail('import_refresh_version');
  if((mrn!==null&&currentMrn!==mrn)||(expectedId&&current!==expectedId))return fail('import_case');
  if(mode==='refresh-probe')return {ok:true,caseId:current,mrn:currentMrn};
  if(!expectedId||mrn!==currentMrn)return fail('import_case');
 }else{
  let receipt;try{receipt=JSON.parse(field('his-created-receipt')?.value||'');}catch{return fail('import_form');}
  const created=Date.parse(receipt.created_at);
  if(currentMrn!==mrn||receipt?.event!=='case_created'||receipt.case_id!==current||receipt.mrn!==mrn||!Number.isFinite(created)||created<startedAt-30000||created>startedAt+120000||(expectedId&&current!==expectedId))return fail('import_case');
 }
 if(mode==='auto-probe')return document.getElementById('his-v05-approval')?.dataset[manualInitial?'autoManual':refresh?'autoRefresh':'autoAdmission']==='1'?{ok:true,caseId:current}:fail('import_auto_version');
 if(rawPayload===null&&['stage','preview'].includes(mode))return {ok:true,caseId:current};
 // Never stage treatment data into an older Workspace that cannot store it.
 if(rawPayload!==null){let includesTreatment=false;try{includesTreatment=Object.hasOwn(JSON.parse(rawPayload)?.records||{},'treatment_records');}catch{}
  if(includesTreatment&&document.getElementById('his-v05-approval')?.dataset.treatment!=='1')return fail('import_treatment_version');
 }
 const status=document.getElementById('his-record-status');
 if(mode==='verify'){
  const input=field('his-import-payload');
  if(!input||!status)return fail('import_form');
  return {ok:true,applied:input.value.trim()===''&&status.textContent.includes('Portal Import Status｜已匯入：'),caseId:current};
 }
 const input=field('his-import-payload');if(!input||input.disabled||input.readOnly)return fail('import_form');
 if(mode==='apply'){
  if(input.value!==rawPayload)return fail('import_existing');
  const root=document.getElementById('his-apply-records');
  const buttons=root?(root.matches('button')?[root]:[...root.querySelectorAll('button')]):[];
  if(buttons.length!==1||buttons[0].disabled||buttons[0].getAttribute('aria-disabled')==='true'||buttons[0].textContent.trim()!=='Apply imported records'||!status)return fail('import_form');
  buttons[0].click();return {ok:true,submitted:true,caseId:current};
 }
 if(input.value.trim()&&input.value!==rawPayload)return fail('import_existing');
 const proto=input instanceof HTMLTextAreaElement?HTMLTextAreaElement.prototype:HTMLInputElement.prototype;
 Object.getOwnPropertyDescriptor(proto,'value').set.call(input,rawPayload);input.dispatchEvent(new Event('input',{bubbles:true}));input.dispatchEvent(new Event('change',{bubbles:true}));
 return input.value===rawPayload?{ok:true,caseId:current}:fail('import_form');
}
async function bindPreviewCase(job){
 const c=job.importContext;if(!c||!Number.isInteger(c.workspaceTabId))return;
 for(let attempt=0;attempt<3&&!job.cancelled;attempt++){
  try{const r=await run(c.workspaceTabId,workspaceImportTarget,[c.workspaceSite.origin,c.mrn,c.caseId||null,null,c.startedAt,'stage',!!c.refresh,!!c.manualInitial],c.workspaceDocumentId);if(r?.result?.ok&&r.documentId===c.workspaceDocumentId){c.caseId=r.result.caseId;return;}c.bindCode=r?.result?.code||'import_case';if(c.bindCode==='import_disabled')return;}catch{c.bindCode='import_access';}
  if(attempt<2)await wait(400);
 }
}
async function stagePreviewImport(msg,sender){
 if(sender.url!==chrome.runtime.getURL('preview.html')||sender.frameId!==0||!sender.tab||msg.confirmed!==true)return bad('import_access');
 const job=previewJobForSender(sender);if(!job||job.cancelled)return bad('timeline_preview_expired');
 return await importBoundJob(job);
}
async function importBoundJob(job,automatic=false){
 if(!job||job.cancelled||job.status==='running'||job.importing)return bad('import_access');
 const incomplete=job.status!=='done'||(job.errors||[]).length>0||job.deferredPDF>0||job.erConsult?.returnWard==='failed'||(job.examinations||[]).some(x=>x.sections?.some(s=>s.label==='擷取範圍（部分報告）')||(['PDF','Treatment'].includes(x.type)&&!x.date));
 if(job.errors?.some(e=>['timeline_patient_mismatch','timeline_admission_mrn_missing','restricted','origin','er_consult_patient','er_consult_visit_mismatch','er_consult_restricted','er_consult_origin'].includes(e.code)))return bad('import_identity');
 if(automatic&&(incomplete||(Number.isFinite(job.total)&&Number.isFinite(job.done)&&job.done!==job.total)))return bad('import_review_required');
 if(job.importSubmitted)return job.importVerified?{ok:true,applied:true}:bad('import_unconfirmed');
 const ctx=job.importContext;if(!ctx)return bad('import_case');
 job.importing=true;
 try{
 if(!ctx.caseId)await bindPreviewCase(job);if(!ctx.caseId)return bad(ctx.bindCode||'import_case');
 const c=await config();if(!c.workspace||c.workspace.origin!==ctx.workspaceSite.origin||c.workspace.path!==ctx.workspaceSite.path||!matches(await chrome.tabs.get(ctx.workspaceTabId),c.workspace))return bad('import_access');
 if(automatic){const a=await run(ctx.workspaceTabId,workspaceImportTarget,[c.workspace.origin,ctx.mrn,ctx.caseId,null,ctx.startedAt,'auto-probe',!!ctx.refresh,!!ctx.manualInitial],ctx.workspaceDocumentId);if(!a?.result?.ok||a.documentId!==ctx.workspaceDocumentId)return bad('import_auto_version');}
 const mapped=mapRecords(job.records,job.examinations||[],job.erConsult,ctx.refresh?'':job.currentAdmissionDate||'');if(!Object.keys(mapped.records).length)return bad('import_empty');
 const payload=JSON.stringify({case_id:ctx.caseId,mrn:ctx.mrn,records:mapped.records,latest_admission_length:Array.from(mapped.latestAdmission).length,...(ctx.manualInitial?{manual_initial:true,...(incomplete?{partial:true}:{})}:{}),...(ctx.refresh?{refresh:true,retrieval_settings:ctx.settings,partial:incomplete,retrieved_at:new Date(ctx.startedAt).toISOString()}: {})});
 if(payload.length>500000)return bad('import_size');
 if(job.cancelled)return bad('timeline_preview_expired');
 if(job.cancelled)return bad('timeline_preview_expired');
 const r=await run(ctx.workspaceTabId,workspaceImportTarget,[c.workspace.origin,ctx.mrn,ctx.caseId,payload,ctx.startedAt,'stage',!!ctx.refresh,!!ctx.manualInitial],ctx.workspaceDocumentId);
 if(!r?.result?.ok||r.documentId!==ctx.workspaceDocumentId)return r?.result?.ok?bad('import_access'):r?.result||bad('import_access');
 // A trusted Preview confirmation or the explicit Retrieve Medical Records action authorizes this one submission.
 // Keep the same server callback, Case/MRN checks, and no-overwrite rules.
 await wait(350);
 if(job.cancelled)return bad('import_staged');
 if(!matches(await chrome.tabs.get(ctx.workspaceTabId),c.workspace))return bad('import_staged');
 job.importSubmitted=true;
 await saveCaptureCache(job);
 const a=await run(ctx.workspaceTabId,workspaceImportTarget,[c.workspace.origin,ctx.mrn,ctx.caseId,payload,ctx.startedAt,'apply',!!ctx.refresh,!!ctx.manualInitial],ctx.workspaceDocumentId);
 if(!a?.result?.submitted||a.documentId!==ctx.workspaceDocumentId){
  if(a?.documentId===ctx.workspaceDocumentId&&a.result?.ok===false){job.importSubmitted=false;return bad('import_staged');}
  return bad('import_unconfirmed');
 }
 for(let i=0;i<(mapped.records.er_admission_chief?120:24)&&!job.cancelled;i++){
  await wait(500);
  const v=await run(ctx.workspaceTabId,workspaceImportTarget,[c.workspace.origin,ctx.mrn,ctx.caseId,null,ctx.startedAt,'verify',!!ctx.refresh,!!ctx.manualInitial],ctx.workspaceDocumentId);
  if(v?.documentId!==ctx.workspaceDocumentId||!v?.result?.ok)return bad('import_unconfirmed');
  if(v.result.applied){job.importVerified=true;return {ok:true,applied:true};}
 }
 return bad('import_unconfirmed');
 }catch{return bad(job.importSubmitted?'import_unconfirmed':'import_access');}finally{job.importing=false;await saveCaptureCache(job);}
}
