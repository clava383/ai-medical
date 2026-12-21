// Native Portal tabs can be placed beside the active Workspace and have a
// different opener. Treat position/opener as irrelevant. Never rearrange tabs.
async function makeForegroundGuard(initialPortalIds=[],workspaceId=null){
 const work=new Set(initialPortalIds),recent=Number.isInteger(workspaceId)?[workspaceId]:[],known=new Set();
 const hospitalHosts=new Set(['ihisaw.ntuh.gov.tw','portal.ntuh.gov.tw','ehisaw.ntuh.gov.tw']);
 const nativeURL=t=>[t?.url,t?.pendingUrl].some(value=>{try{
  const u=new URL(value);
  return u.protocol==='https:'&&hospitalHosts.has(u.hostname)||
         /\/(?:mock_his|mock_timeline|mock_record|mock_progress)\.html$/.test(u.pathname);
 }catch{return false;}});
 let stopped=false,revision=0;
 const remember=async(tabId)=>{
  const ticket=++revision;
  try{
   const t=await chrome.tabs.get(tabId);
   if(stopped||ticket!==revision||work.has(tabId)||nativeURL(t))return;
   // A native window may briefly appear as about:blank or without a URL.
   // Do not replace the last real user tab with a transient blank/loading tab.
   if(t.url==='about:blank'||t.url==='about:srcdoc'||(tabId!==workspaceId&&(!known.has(tabId)||t.status==='loading')&&!t.url))return;
   const w=await chrome.windows.get(t.windowId);
   if(stopped||ticket!==revision||!w.focused||!t.active)return;
   if(recent.at(-1)!==tabId)recent.push(tabId);if(recent.length>15)recent.shift();
  }catch{}
 };
 const activated=info=>{void remember(info.tabId);};
 const focused=id=>{if(id<0)return;void chrome.tabs.query({windowId:id,active:true}).then(t=>t[0]&&remember(t[0].id)).catch(()=>{});};
 try{for(const t of await chrome.tabs.query({}))known.add(t.id);}catch{}
 const updated=(id,change,t)=>{
  if(t.active&&(change.url||change.status==='complete')){void remember(id);}
  if(change.status==='complete')known.add(id);
 };
 try{
  chrome.tabs.onActivated?.addListener(activated);chrome.windows.onFocusChanged?.addListener(focused);
  chrome.tabs.onUpdated?.addListener(updated);
  const w=await chrome.windows.getLastFocused();if(w?.focused){const t=(await chrome.tabs.query({windowId:w.id,active:true}))[0];if(t)await remember(t.id);}
 }catch{}
 return {
  track(id){if(Number.isInteger(id))work.add(id);},
  async restoreIfStolen(id){
   if(stopped)return;work.add(id);
   try{
    const native=await chrome.tabs.get(id), win=await chrome.windows.get(native.windowId);
    if(!native.active||!win.focused)return; // User moved elsewhere: do nothing.
    let t=null;
    for(const candidate of [...recent].reverse()){
     if(work.has(candidate))continue;
     try{const tab=await chrome.tabs.get(candidate);if(!nativeURL(tab)){t=tab;break;}}catch{}
    }
    if(!t)return;
    const latestNative=await chrome.tabs.get(id),latestWindow=await chrome.windows.get(latestNative.windowId);
    if(!latestNative.active||!latestWindow.focused||stopped)return;
    await chrome.tabs.update(t.id,{active:true});
    if(t.windowId!==latestNative.windowId)await chrome.windows.update(t.windowId,{focused:true});
   }catch{}
  },
  dispose(){stopped=true;try{chrome.tabs.onActivated?.removeListener(activated);chrome.windows.onFocusChanged?.removeListener(focused);chrome.tabs.onUpdated?.removeListener(updated);}catch{}}
 };
}
