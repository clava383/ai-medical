const assert=require('node:assert/strict'),vm=require('node:vm'),fs=require('fs'),path=require('path');
const source=fs.readFileSync(path.join(__dirname,'../record-import.js'),'utf8');
async function scenario(kind){
 const site={origin:'https://workspace.invalid',path:'/'},calls=[],payloads=[];
 const job={status:'partial',scanFinished:true,records:[{type:'OPD'}],examinations:[],errors:[{type:'Lab',code:'exam_template_unknown'}],importContext:{workspaceSite:site,workspaceDocumentId:'doc',workspaceTabId:9,caseId:'case',mrn:'0000001',startedAt:Date.now(),manualInitial:true,refresh:false}};
 if(kind==='identity')job.errors.push({code:'timeline_patient_mismatch'});
 if(kind==='permission')job.errors.push({code:'restricted'});
 if(kind==='aborted')job.scanFinished=false;
 if(kind==='refresh'){job.importContext.manualInitial=false;job.importContext.refresh=true;}
 if(kind==='partialPDF'){job.status='done';job.errors=[];job.examinations=[{type:'PDF',date:'',sections:[]}];}
 const g={Date,URL,bad:code=>({ok:false,code}),config:async()=>({workspace:site}),matches:()=>true,wait:async()=>{},saveCaptureCache:async()=>true,mapRecords:()=>({records:{outpatient_notes:'verified synthetic note'},latestAdmission:''}),chrome:{tabs:{get:async()=>({url:site.origin+'/'})}},run:async(id,fn,args,doc)=>{
  const mode=args[5];calls.push(mode);assert.equal(id,9);assert.equal(doc,'doc');if(args[3])payloads.push(JSON.parse(args[3]));
  
  return {documentId:doc,result:{ok:true,submitted:mode==='apply',applied:mode==='verify'}};
 }};
 vm.createContext(g);vm.runInContext(source,g);
 const r=await g.importBoundJob(job,kind!=='manualConfirm');
 const expected=kind==='manualConfirm'?null:({identity:'import_identity',permission:'import_identity'}[kind]||'import_review_required');
 if(expected){assert.equal(r.code,expected);assert(!calls.includes('apply'));return;}
 assert(r.ok&&job.importVerified);assert.deepEqual(calls,['stage','apply','verify']);assert(payloads.every(p=>p.partial===true&&p.manual_initial===true&&p.records.outpatient_notes==='verified synthetic note'&&!p.refresh));
}
(async()=>{for(const s of ['normal','partialPDF','identity','permission','aborted','refresh','manualConfirm'])await scenario(s);console.log('PASS partial capture auto-import blocked; explicit manual confirmation still succeeds, identity/permission blocked');})().catch(e=>{console.error(e);process.exit(1)});
