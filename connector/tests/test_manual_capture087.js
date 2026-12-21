const assert=require('node:assert/strict'),vm=require('node:vm'),fs=require('node:fs'),path=require('node:path');
const read=n=>fs.readFileSync(path.join(__dirname,'..',n),'utf8');
const site={origin:'https://workspace.invalid',path:'/'},mrn='0000001',caseId='9cbe3292-5215-4b00-a0ba-0d3d89e36f11';
function target(){
 const approval={dataset:{enabled:'1',refresh:'1',manualCapture:'1',autoManual:'1',autoRefresh:'1',autoAdmission:'0'}};
 let state='待首次擷取';
 const summary={querySelectorAll:()=>[['Case ID:',caseId],['病歷號 MRN:',mrn],['Status:','Active'],['Portal 擷取狀態:',state]].map(([k,v])=>({textContent:k+' '+v,querySelector:()=>({textContent:k})}))};
 const els={'his-v05-approval':approval,'his-current-case':summary,'clinical-workspace-panel':{}};
 const ctx={document:{title:'Clinical AI Workspace',getElementById:id=>els[id]},location:{origin:site.origin},getComputedStyle:()=>({display:'block'})};
 vm.createContext(ctx);vm.runInContext(read('record-import.js'),ctx);
 const probe=()=>ctx.workspaceImportTarget(site.origin,null,null,null,0,'capture-probe');
 assert.equal(probe().refresh,false);
 assert(ctx.workspaceImportTarget(site.origin,mrn,caseId,null,0,'auto-probe',false,true).ok);
 assert.equal(ctx.workspaceImportTarget(site.origin,'0000002',caseId,null,0,'stage',false,true).code,'import_case');
 assert.equal(ctx.workspaceImportTarget(site.origin,mrn,'wrong',null,0,'stage',false,true).code,'import_case');
 state='已擷取';assert.equal(probe().refresh,true);
 assert.equal(ctx.workspaceImportTarget(site.origin,mrn,caseId,null,0,'auto-probe',false,true).code,'import_capture_state');
 assert(ctx.workspaceImportTarget(site.origin,mrn,caseId,null,0,'preview',false,true).ok);
 assert(ctx.workspaceImportTarget(site.origin,mrn,caseId,null,0,'auto-probe',true,false).ok);
 delete approval.dataset.manualCapture;assert.equal(probe().code,'import_capture_version');
}
async function bound(){
 const calls=[],sent=[];
 const g={Date,URL,bad:code=>({ok:false,code}),config:async()=>({workspace:site}),matches:()=>true,wait:async()=>{},saveCaptureCache:async()=>true,mapRecords:(r,e,c,d)=>{assert.equal(d,'2026-12-14');return {records:{outpatient_notes:'synthetic note',admission_date:'2026/12/14'},latestAdmission:''}},chrome:{tabs:{get:async()=>({url:site.origin+'/'})}},run:async(id,fn,args,doc)=>{assert.equal(args[6],false);assert.equal(args[7],true);const mode=args[5];calls.push(mode);if(args[3])sent.push(JSON.parse(args[3]));return {documentId:doc,result:{ok:true,submitted:mode==='apply',applied:mode==='verify'}};}};
 vm.createContext(g);vm.runInContext(read('record-import.js'),g);
 const job={status:'done',records:[{}],errors:[],examinations:[],currentAdmissionDate:'2026-12-14',erConsult:{status:'no_er'},importContext:{workspaceTabId:2,workspaceDocumentId:'doc',workspaceSite:site,mrn,caseId,startedAt:Date.now(),refresh:false,manualInitial:true}};
 assert((await g.importBoundJob(job,true)).ok);
 assert.deepEqual(calls,['auto-probe','stage','apply','verify']);assert(sent.every(p=>p.manual_initial===true&&!('refresh' in p)&&p.records.admission_date==='2026/12/14'));
}
async function bridge(){
 const sent=[],handlers=[];
 class Element {constructor(id){this.id=id;}closest(s){return s==='button'||s==='#'+this.id?this:null;}}
 const els={'his-import-patient':{},'his-connector-client-status':{},'his-refresh-client-status':{},'clinical-connector-version':{dataset:{}}};
 const ctx={Element,MutationObserver:class{observe(){}disconnect(){}},document:{documentElement:{},getElementById:id=>els[id],addEventListener:(t,f)=>{if(t==='click')handlers.push(f)}},chrome:{runtime:{getManifest:()=>({version:'0.8.7'}),sendMessage:async m=>{sent.push(m.type);return {ok:true,version:'0.8.7',timelineTicket:{ignored:true}};}}},globalThis:null};
 ctx.globalThis=ctx;vm.createContext(ctx);vm.runInContext(read('bridge.js'),ctx);
 await new Promise(r=>setImmediate(r));
 async function click(id){const e={type:'click',target:new Element(id),isTrusted:true,preventDefault(){},stopImmediatePropagation(){}};for(const h of handlers)await h(e);await new Promise(r=>setImmediate(r));}
 await click('his-import-patient');
 await click('his-create-case');
 assert.deepEqual(sent,['bridge:hello','bridge:start']);
 await click('his-import-records');
 assert.deepEqual(sent,['bridge:hello','bridge:start','bridge:capture']);
 assert(!read('background.js').includes("await timelineWorkflow(sender,msg.ticket"));
}
(async()=>{target();await bound();await bridge();console.log('PASS no Create Case capture, explicit first import with admission date, subsequent refresh, stale/changed case protection and completed Preview access');})().catch(e=>{console.error(e);process.exit(1)});
