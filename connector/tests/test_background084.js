const assert=require('node:assert/strict'),vm=require('node:vm'),fs=require('node:fs'),path=require('node:path');
const read=f=>fs.readFileSync(path.join(__dirname,'..',f),'utf8');
const session={},tabs=new Map([[9,{id:9,url:'https://workspace.invalid/',active:true,windowId:1}]]),removed=[];let creates=0,active=9,documentId='workspace-doc';
const g={Date,URL,bad:code=>({ok:false,code}),wait:async()=>{},matches:(tab,site)=>tab.url===site.origin+site.path,run:async()=>({documentId,result:true}),chrome:{runtime:{getURL:p=>'extension://mock/'+p},
 storage:{session:{setAccessLevel:async({accessLevel})=>assert.equal(accessLevel,'TRUSTED_CONTEXTS'),set:async value=>Object.assign(session,structuredClone(value)),get:async k=>({[k]:structuredClone(session[k])}),remove:async k=>delete session[k]}},
 tabs:{get:async id=>{if(!tabs.has(id))throw Error('gone');return {...tabs.get(id),active:active===id};},create:async args=>{assert(args.active);const t={id:++creates+20,url:args.url,active:true,windowId:1};tabs.set(t.id,t);active=t.id;return t;},update:async(id,args)=>{assert(args.active);active=id;return {id,active:true,windowId:1};},onRemoved:{addListener:fn=>removed.push(fn)},remove:async id=>tabs.delete(id)},windows:{get:async()=>({focused:true}),update:async()=>({})}}};
vm.createContext(g);for(const f of ['timeline-background.js','capture-cache.js','workspace-status-data.js'])vm.runInContext(read(f),g);
const sender={tab:{id:9},documentId:'workspace-doc'},msg={caseId:'case',mrn:'0000001'};
(async()=>{
 vm.runInContext(`previews.set('job',{id:'job',status:'done',previewTabId:null,records:[{text:'synthetic clinical data'}],examinations:[],errors:[],importContext:{workspaceTabId:9,workspaceDocumentId:'workspace-doc',workspaceSite:{origin:'https://workspace.invalid',path:'/'},caseId:'case',mrn:'0000001',startedAt:1},examResults:{},bounds:{}})`,g);
 const j=vm.runInContext("previews.get('job')",g);assert.equal(creates,0);assert(await g.saveCaptureCache(j));assert.equal(active,9);
 vm.runInContext('previews.clear()',g);await g.restoreCaptureCache();const restored=vm.runInContext("previews.get('job')",g);assert(restored);assert.equal(restored.records[0].text,'synthetic clinical data');assert.equal(creates,0);
 const status=vm.runInContext('workspaceStatusSnapshot(previews.get("job"))',g);assert(!JSON.stringify(status).includes('synthetic clinical data'));
 await g.openCapturePreview(restored);assert.equal(creates,1);const id=restored.previewTabId;assert.equal(active,id);await g.openCapturePreview(restored);assert.equal(creates,1);
 assert(g.previewReply({type:'preview:get'},{tab:{id},frameId:0,url:'extension://mock/preview.html'}).ok);
 assert(!g.previewReply({type:'preview:get'},{tab:{id:99},frameId:0,url:'extension://mock/preview.html'}).ok);
 tabs.delete(id);removed[0](id);await new Promise(r=>setTimeout(r,0));assert.equal(restored.previewTabId,null);assert.equal(restored.cancelled,undefined);
 active=9;await g.openCapturePreview(restored);assert.equal(creates,2);
 // Worker recreation never accepts cached reports for a replaced workspace document.
 await g.saveCaptureCache(restored);vm.runInContext('previews.clear()',g);documentId='different-doc';await g.restoreCaptureCache();assert.equal(vm.runInContext('previews.size',g),0);
 console.log('PASS background job retained in session memory, lazy/reused Preview, close without cancellation, metadata-only status and document isolation');
})().catch(e=>{console.error(e);process.exit(1)});
