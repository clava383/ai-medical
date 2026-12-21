const CAPTURE_CACHE_KEY='clinicalCapture084';
const CAPTURE_CACHE_TTL=60*60*1000;
async function clearCaptureCache(){
 try{await chrome.storage.session?.remove(CAPTURE_CACHE_KEY);}catch{}
}
async function saveCaptureCache(job){
 if(!job||job.cancelled||job.status==='running'||previews.get(job.id)!==job)return false;
 try{
  if(!chrome.storage.session){job.cacheUnavailable=true;return false;}
  // TRUSTED_CONTEXTS is the default; explicitly enforce it where supported.
  if(chrome.storage.session.setAccessLevel)await chrome.storage.session.setAccessLevel({accessLevel:'TRUSTED_CONTEXTS'});
  job.expiresAt ||= Date.now()+CAPTURE_CACHE_TTL;job.cacheUnavailable=false;
  const {previewOpening,...snapshot}=job;
  await chrome.storage.session.set({[CAPTURE_CACHE_KEY]:{expiresAt:job.expiresAt,job:snapshot}});
  return true;
 }catch{job.cacheUnavailable=true;await clearCaptureCache();return false;}
}
let restoringCapture=null;
async function restoreCaptureCache(){
 for(const j of previews.values())if(j.expiresAt&&j.expiresAt<=Date.now()&&!j.importing){clearCaptureJob(j);await clearCaptureCache();}
 if(previews.size||timelineBusy)return;
 if(restoringCapture)return restoringCapture;
 restoringCapture=(async()=>{
  try{
   const saved=(await chrome.storage.session?.get(CAPTURE_CACHE_KEY))?.[CAPTURE_CACHE_KEY],j=saved?.job;
   if(previews.size||timelineBusy)return;
   if(!j||saved.expiresAt<=Date.now()||j.cancelled||!['done','partial'].includes(j.status)||typeof j.id!=='string'){await clearCaptureCache();return;}
   const ctx=j.importContext;
   if(typeof config==='function'){const c=await config();if(c.workspace?.origin!==ctx?.workspaceSite?.origin||c.workspace?.path!==ctx?.workspaceSite?.path){await clearCaptureCache();return;}}
   if(!ctx?.workspaceDocumentId||!ctx?.caseId){await clearCaptureCache();return;}
   const t=await chrome.tabs.get(ctx.workspaceTabId);
   if(!matches(t,ctx.workspaceSite)){await clearCaptureCache();return;}
   const d=await run(ctx.workspaceTabId,timelineDocumentProbe,[]);
   if(d?.documentId!==ctx.workspaceDocumentId){await clearCaptureCache();return;}
   if(previews.size||timelineBusy)return;
   j.importing=false;j.previewOpening=null;
   previews.set(j.id,j);
  }catch{await clearCaptureCache();}
 })();
 try{await restoringCapture;}finally{restoringCapture=null;}
}
