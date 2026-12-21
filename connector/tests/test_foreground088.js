const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
const src=fs.readFileSync(path.join(__dirname,'..','foreground-guard.js'),'utf8');
const event=()=>{const listeners=new Set();return {addListener:f=>listeners.add(f),removeListener:f=>listeners.delete(f),fire:(...a)=>{for(const f of listeners)f(...a)},size:()=>listeners.size}};
(async()=>{
 const ward='https://ihisaw.ntuh.gov.tw',er='https://ehisaw.ntuh.gov.tw';
 let active=9,focused=1;const updates=[],tabs=new Map([[1,{id:1,url:ward+'/ward',windowId:1}],[9,{id:9,url:'https://workspace.invalid/',windowId:1}],[10,{id:10,url:'https://external.invalid/',windowId:2}]]);
 const onActivated=event(),onUpdated=event(),onFocusChanged=event();
 const view=t=>({...t,active:t.id===active,status:t.status||'complete'});
 const chrome={tabs:{get:async id=>{if(!tabs.has(id))throw Error('closed');return view(tabs.get(id));},query:async args=>[...tabs.values()].map(view).filter(t=>(args.windowId===undefined||args.windowId===t.windowId)&&(!args.active||t.active)),update:async(id,args)=>{assert(args.active);updates.push(id);active=id;},onActivated,onUpdated},windows:{get:async id=>({focused:focused===id}),getLastFocused:async()=>({id:focused,focused:true}),update:async(id,args)=>{assert(args.focused);focused=id;},onFocusChanged}};
 const ctx={URL,chrome};vm.createContext(ctx);vm.runInContext(src,ctx);
 const guard=await ctx.makeForegroundGuard([1],9);const tick=()=>new Promise(r=>setImmediate(r));
 async function select(id){active=id;focused=tabs.get(id).windowId;onActivated.fire({tabId:id});await tick();}
 // Edge gives the hospital native tab the Workspace opener, not ward.
 tabs.set(20,{id:20,url:'about:blank',pendingUrl:ward+'/timeline',status:'loading',windowId:1,openerTabId:9});await select(20);
 tabs.get(20).url=ward+'/timeline';tabs.get(20).status='complete';onUpdated.fire(20,{status:'complete'},view(tabs.get(20)));await tick();
 await guard.restoreIfStolen(20);assert.equal(active,9);
 // The user moves to a different window while the extraction runs.
 await select(10);
 tabs.set(21,{id:21,url:er+'/consult',windowId:1,openerTabId:9});await select(21);
 await guard.restoreIfStolen(21);assert.equal(active,10);assert.equal(focused,2);
 // All three native tabs exist simultaneously: no focus changes if user
 // is already in their external tab and another native tab finishes.
 tabs.set(22,{id:22,url:ward+'/progress',windowId:1,openerTabId:9});
 await guard.restoreIfStolen(22);assert.equal(active,10);
 await select(22);await guard.restoreIfStolen(22);assert.equal(active,10);
 assert.deepEqual(updates,[9,10,10]);guard.dispose();assert.equal(onActivated.size()+onUpdated.size()+onFocusChanged.size(),0);
 console.log('PASS Workspace-opener native timeline/consult/progress, transient blank, other window focus, no forced navigation');
})().catch(e=>{console.error(e);process.exit(1)});
