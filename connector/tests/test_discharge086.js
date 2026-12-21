const assert=require('node:assert/strict'),vm=require('node:vm'),fs=require('node:fs'),path=require('node:path');
const src=fs.readFileSync(path.join(__dirname,'..','discharge.js'),'utf8');
const origin='https://mock.invalid',progressPath='/WebApplication/InPatient/Ward/InsertProgressNoteContent.aspx',mrn='0000001',admit='2026-12-14',today='2026-12-18',caseId='9cbe3292-5215-4b00-a0ba-0d3d89e36f11',request='11111111-1111-4111-8111-111111111111';
const noteText='S: synthetic only\n\n[Event]\n1215 synthetic procedure\n\n  trailing spaces  \n';
class Node {
 constructor(id='',text=''){this.id=id;this.innerText=this.textContent=text;this.dataset={};this.isConnected=true;this.tagName='DIV';this.attrs={};this.events=[];}
 getClientRects(){return this.invisible?[]:[1];}
 closest(sel){if(sel==='tr')return this.row;return null;}
 getAttribute(k){return this.attrs[k]||'';}
 click(){this.clicks=(this.clicks||0)+1;}
 querySelectorAll(){return [];}
 dispatchEvent(e){this.events.push(e.type);}
}
class Input extends Node {constructor(id,v){super(id);this.tagName='INPUT';this.type='text';this._value=v;this.readOnly=true;}get value(){return this._value;}set value(v){this._value=v;}}
class TextArea extends Node {constructor(id,v){super(id);this.tagName='TEXTAREA';this._value=v;}get value(){return this._value;}set value(v){this._value=v;}}
class Event {constructor(type,opts={}){this.type=type;Object.assign(this,opts);}}
const anchor=(id,text,cells)=>{const a=new Node(id,text);a.attrs.href="javascript:__doPostBack('"+id.replaceAll('_','$') +"','')";const row=new Node('',cells.join(' '));row.cells=cells.map(t=>new Node('',t));a.row=row;return a;};
function base(document,path=progressPath){const c={Date,URL,document,location:{origin,pathname:path},window:{__doPostBack(){}},getComputedStyle:()=>({visibility:'visible',display:'block'}),setTimeout:f=>f(),HTMLInputElement:Input,HTMLTextAreaElement:TextArea,Event,CustomEvent:Event};vm.createContext(c);vm.runInContext(src,c);return c;}
const wardPrefix='NTUHWeb1_QueryInPatientPersonAccountControl1_DataGridAccountList_ctl';
function ward(){
 const newer=anchor(wardPrefix+'02_LinkProgressNote','程',[mrn,'2026/12/14']),older=anchor(wardPrefix+'03_LinkProgressNote','程',[mrn,'2026/11/01']);
 const c=base({querySelectorAll:()=>[newer,older]},'/ward');
 assert(c.openProgressEntry(origin,mrn,'2026/12/14').ok);
 assert.equal(newer.clicks,1);assert.equal(older.clicks,undefined);
 assert.equal(c.openProgressEntry(origin,mrn,'2026/11/01').code,'discharge_ward_date');
 assert.equal(c.openProgressEntry(origin,'0000002','2026/12/14').code,'discharge_progress_link');
 newer.attrs.href='javascript:malicious()';assert.equal(c.openProgressEntry(origin,mrn,'2026/12/14').code,'discharge_postback');
}
function progress(){
 const prefix='NTUHWeb1_BlankNoteMainTab_',listPrefix='NTUHWeb1_ucProgressNoteList_grvSOList_ctrl';
 const unrelated=anchor(listPrefix+'0_NoteName','OP Summary',['12-18','OP Summary']),top=anchor(listPrefix+'1_NoteName','Progress Note/Weekl..',['12-18','Progress Note/Weekl..','R']),other=anchor(listPrefix+'2_NoteName','Progress Note',['12-17','Progress Note']);
 const fields=['YearInput','MonthInput','DayInput'].map((s,i)=>new Input(prefix+'ucInsertDateTime_'+s,['2026','12','18'][i]));
 const content=new TextArea(prefix+'txbBlankContnt',noteText);
 const map=Object.fromEntries([...fields,content].map(x=>[x.id,x]));
 const doc={readyState:'complete',body:{innerText:'虛構病人(F,1950/01/01,76y) '+mrn+' 入: 2026/12/14 床: TEST 住院中\nProgress'},querySelectorAll:s=>s.startsWith('a[')?[unrelated,top,other]:map[s.match(/\[id="([^"]+)"/)?.[1]]?[map[s.match(/\[id="([^"]+)"/)[1]]]:[]};
 const c=base(doc);
 assert(c.progressRefreshEvidence(origin,progressPath,request,'arm').ok);
 assert.equal(c.progressRefreshEvidence(origin,progressPath,request,'check').changed,false);
 top.row.innerText+=' refreshed';assert.equal(c.progressRefreshEvidence(origin,progressPath,request,'check').changed,true);
 assert(c.progressRefreshEvidence(origin,progressPath,request,'clear').ok);
 assert.equal(c.progressRefreshEvidence(origin,progressPath,request,'check').changed,false);
 doc.body.innerText='虛構病人(F,1950/01/01,76y)\n'+mrn+'\n入院日期: 2026/12/14 床: TEST 住院中\nProgress';
 assert(c.progressNotePage(origin,progressPath,mrn,admit,'probe').ok);
 assert.equal(c.progressNotePage(origin,progressPath,'0000002',admit,'probe').code,'discharge_patient_mismatch');
 assert.equal(c.progressNotePage(origin,progressPath,mrn,'2026-12-13','probe').code,'discharge_stay_mismatch');
 const selected=c.progressNotePage(origin,progressPath,mrn,admit,'select');assert(selected.ok);assert.equal(selected.key.id,top.id);assert.equal(top.clicks,1);assert(!('text' in selected));assert(!unrelated.clicks&&!other.clicks);
 const read=()=>c.progressNotePage(origin,progressPath,mrn,admit,'read',selected.key,today);
 const r=read();assert(r.ok);assert.equal(r.date,'2026/12/18');assert.equal(r.text,noteText);
 fields[2].value='17';assert.equal(read().code,'discharge_note_date');fields[2].value='18';
 fields[0].readOnly=false;assert.equal(read().code,'discharge_note_not_ready');fields[0].readOnly=true;
 content.value='';assert.equal(read().code,'discharge_note_not_ready');content.value=noteText;
 top.textContent='changed';assert.equal(read().code,'discharge_note_changed');top.textContent='Progress Note/Weekl..';
 doc.body.innerText='限制查閱\n'+doc.body.innerText;assert.equal(read().code,'restricted');
}
function workspace(){
 const panel=new Node('clinical-workspace-panel'),status=new Node('his-discharge-client-status'),approval=new Node('his-v05-approval');
 status.dataset={request,caseId};approval.dataset={enabled:'1',discharge:'1'};
 const summary=new Node('his-current-case');summary.querySelectorAll=()=>[['Case ID:',caseId],['病歷號 MRN:',mrn],['Status:','Active']].map(([k,v])=>{const li=new Node('',k+' '+v);li.querySelector=()=>new Node('',k);return li;});
 const events=new TextArea('his-discharge-events',''),date=new Input('his-discharge-date',''),weekly=new TextArea('weekly','previous weekly'),out=new TextArea('out','previous result');
 events.matches=date.matches=()=>true;date.readOnly=false;
 const map=Object.fromEntries([panel,status,approval,summary,events,date,weekly,out].map(x=>[x.id,x]));
 const doc={title:'Clinical AI Workspace',getElementById:id=>map[id],events:[],dispatchEvent(e){this.events.push(e);}};
 const c=base(doc,'/');
 assert(c.workspaceDischargeTarget(origin,request).ok);
 const apply=(id=caseId,req=request)=>c.workspaceDischargeTarget(origin,req,id,mrn,{date:'2026/12/18',text:noteText},'apply');
 assert.equal(apply('00000000-0000-4000-8000-000000000000').code,'discharge_case');
 assert.equal(apply(caseId,'other').code,'discharge_case');
 events.value='handwritten';assert.equal(apply().code,'discharge_existing');assert.equal(date.value,'');assert.equal(events.value,'handwritten');
 events.value='';date.value='2026/12/19';assert.equal(apply().code,'discharge_existing');assert.equal(events.value,'');
 date.value='';const r=apply();assert(r.ok&&r.changed);assert.equal(events.value,noteText);assert.equal(date.value,'2026/12/18');assert.equal(weekly.value,'previous weekly');assert.equal(out.value,'previous result');assert.deepEqual(events.events,['input','change']);assert.equal(doc.events[0].type,'clinical-discharge-filled');assert.equal(doc.events[0].detail,caseId);
 assert.equal(apply().changed,false);
 approval.dataset.enabled='0';assert.equal(apply().code,'import_disabled');
}
async function workflow(kind){
 let now=0,opened=false,selected=false,reads=0,applied=0;const calls=[];
 const site={origin,path:'/ward'},work={origin:'https://workspace.invalid',path:'/'},wardTab={id:1,url:origin+'/ward'},workTab={id:9,url:work.origin+'/'},progressTab={id:3,url:origin+progressPath,openerTabId:['newOtherOpener','reuseOtherOpener','sameWindowUpdated'].includes(kind)?9:1};
 const existing=['reuse','reuseOtherOpener','staleWindow','sameWindowUpdated'].includes(kind);
 const all=()=>[wardTab,workTab,{id:30,url:origin+'/WebApplication/OtherIndependentProj/PatientBasicInfoEdit/EMRTimeLine.aspx',openerTabId:9},{id:31,url:origin+'/consult',openerTabId:9},...(existing||opened?[progressTab]:[])];
 class Clock extends Date {static now(){return now;}}
 const ctx={Date:Clock,URL,isLocal:()=>false,bad:code=>({ok:false,code}),wait:async n=>{now+=n;},matches:(t,s)=>t.url===s.origin+s.path,
   findWardTab:async()=>({ok:true,tabId:1}),lookup:async()=>({ok:true,patient:{mrn},dates:['2026/12/14'],documentId:'warddoc'}),
   makeForegroundGuard:async()=>({track:id=>calls.push('track:'+id),restoreIfStolen:async id=>calls.push('restore:'+id),dispose:()=>calls.push('dispose')}),
   timelineDocumentProbe(){},retrievalBounds080:()=>({today}),RETRIEVAL_DEFAULTS080:{},
   chrome:{tabs:{query:async()=>all(),get:async id=>all().find(t=>t.id===id),create:async()=>{throw Error('must not create Connector window');}}},
   run:async(id,fn,args,doc,world)=>{
    calls.push(fn.name);
    if(fn.name==='workspaceDischargeTarget'){
     if(args.at(-1)==='apply'){applied++;assert.equal(args[1],request);assert.equal(args[2],caseId);assert.equal(args[3],mrn);assert.equal(args[4].text,noteText);assert.equal(args[4].date,'2026/12/18');assert.equal(doc,'wd');return {documentId:'wd',result:kind==='caseChanged'?{ok:false,code:'discharge_case'}:{ok:true,date:'2026/12/18',changed:true}};}
     return {documentId:'wd',result:{ok:true,caseId,mrn}};
    }
    if(fn.name==='progressRefreshEvidence')return {documentId:'oldprogress',result:{ok:true,changed:kind==='sameWindowUpdated'&&args[3]==='check'}};
    if(fn.name==='openProgressEntry'){assert.equal(doc,'warddoc');assert.equal(world,'MAIN');opened=true;return {documentId:'warddoc',result:{ok:true,admissionDate:admit}};}
    if(fn.name==='progressNotePage'){
     if(args[4]==='probe')return {documentId:['staleWindow','sameWindowUpdated'].includes(kind)?'oldprogress':'newprogress',result:kind==='wrongPatient'?{ok:false,code:'discharge_patient_mismatch'}:{ok:true}};
     if(args[4]==='select'){assert.equal(doc,kind==='sameWindowUpdated'?'oldprogress':'newprogress');selected=true;return {documentId:doc,result:{ok:true,key:{id:'test',md:'12-18'},before:'old'}};}
     assert(selected);reads++;
     return {documentId:kind==='sameDoc'||kind==='staleNote'?'newprogress':'noteDoc',result:{ok:true,date:'2026/12/18',text:noteText,fingerprint:kind==='staleNote'?'old':'new'}};
    }
    throw Error(fn.name);
   }};
 vm.createContext(ctx);vm.runInContext(src,ctx);
 const r=await ctx.dischargeWorkflow({tab:{id:9},documentId:'wd'},request,{his:site,workspace:work});
 const expected={staleWindow:'discharge_progress_stale',wrongPatient:'discharge_patient_mismatch',staleNote:'discharge_note_stale',caseChanged:'discharge_case'}[kind];
 if(expected){assert.equal(r.code,expected,kind);assert.equal(applied,kind==='caseChanged'?1:0);}
 else {assert(r.ok,kind);assert.equal(applied,1);assert.equal(reads,2);}
 assert(calls.includes('dispose'));assert(!calls.some(x=>x.includes('preview')));
}
(async()=>{ward();progress();workspace();for(const k of ['new','newOtherOpener','reuse','reuseOtherOpener','sameWindowUpdated','sameDoc','staleWindow','wrongPatient','staleNote','caseChanged'])await workflow(k);console.log('PASS Discharge: top ward link, exact note list + text/date, restrictions & case isolation, no overwrite, new/reused/partial-postback window, stale rejection, no Preview');})().catch(e=>{console.error(e);process.exit(1)});
