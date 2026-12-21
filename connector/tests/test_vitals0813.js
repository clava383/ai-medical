const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const code=fs.readFileSync(path.join(__dirname,'..','vitals.js'),'utf8');
const origin='https://fixture.invalid',mrn='0000001',admit='2026-12-14',request='r';
const base='NTUHWeb1_TPRDrugSvgBox_',header='NTUHWeb1_PatientAbstractBasicInfo1_';
const cats=['Antibiotics','Anodyne','Hematological','Others','MAR'];
function makeFixture(data){
 const ids={};let mutation;
 class Node{
  constructor(tag='div',attrs={},txt=''){this.tagName=tag;this.attrs=attrs;this.id=attrs.id||'';this.textContent=txt;this.innerText=txt;this.type=attrs.type;this.value=attrs.value;this.checked=!!attrs.checked;this.isConnected=true;this.clicks=0;}
  getAttribute(key){return this.attrs[key]??null;}
  getClientRects(){return [1];}
  click(){this.clicks++;if(this.type==='checkbox')this.checked=!this.checked;else if(this.value==='顯示處方')this.value='隱藏處方';}
  querySelector(){return null;}querySelectorAll(){return [];}
 }
 const put=(id,tag,attrs={},text='')=>ids[id]=new Node(tag,{...attrs,id},text);
 put('TPRScaleWrapper','div');const btn=put('NTUHWeb1_btnShowPrescription','input',{type:'submit',value:'隱藏處方'});const io=put('ckbIO','input',{type:'checkbox',checked:true});
 for(const k of cats)put(base+'ckb'+k,'input',{type:'checkbox',checked:true});
 put(header+'lblChartNo','span',{},mrn);put(header+'PatientInDateLabel','span',{},'2026/12/14');
 const records=data.records.map(r=>new Node('li',r)),table=put('TableCode','div');table.querySelectorAll=()=>records;
 const svgNodes=data.svg.map(n=>new Node(n.tag,n.attrs,n.text)),svg=new Node('svg');svg.querySelectorAll=q=>q==='text'?svgNodes.filter(n=>n.tagName==='text'):svgNodes.filter(n=>['line','path'].includes(n.tagName)&&n.getAttribute('onmousemove'));
 const chart=put(base+'svgContainer','div');chart.querySelector=q=>q==='svg'?svg:null;
 const doc={title:'synthetic',body:{innerText:''},readyState:'complete',documentElement:{},getElementById:id=>ids[id],querySelector:()=>null};
 const c={document:doc,location:{origin},window:{},Date,URL,MutationObserver:class{constructor(f){mutation=f;}observe(){}disconnect(){}},setTimeout:f=>f(),getComputedStyle:()=>({display:'block',visibility:'visible'})};vm.createContext(c);vm.runInContext(code,c);
 return {c,ids,btn,io,run:(mode,choice='')=>c.vitalPage(origin,mrn,admit,request,mode,choice),mutate:()=>mutation()};
}
const synthetic={records:[
 {id:'VitalSign_TPR_synthetic_1',mytime:'2026/12/20 07:00:00',myvalue:'36.7/75/16',myvalueform:'36.7/75/16',mynote:'None'},
 {id:'Coma_ComaIndex_synthetic_2',mytime:'2026/12/20 07:00:00',myvalue:'E4M6V5',myvalueform:'E<sub>4</sub>M<sub>6</sub>V<sub>5</sub>',mynote:'None'}
],svg:[
 {tag:'text',text:'12/20',attrs:{x:'140',y:'12'}},{tag:'text',text:'12/21',attrs:{x:'260',y:'12'}},
 {tag:'text',text:'Synthetic drug',attrs:{x:'0',onmouseover:'showTip(evt,"Synthetic product",0);'}},
 {tag:'line',attrs:{x1:'145',x2:'280',onmousemove:'showTip(evt,"1 tab PO QD",0);'}},
 {tag:'path',attrs:{d:'M 170 38 V 32',onmousemove:'showTip(evt,"06點00分 1tab",0);'}},
 {tag:'path',attrs:{d:'M 290 38 V 32',onmousemove:'showTip(evt,"暫停 :: 06點00分 0tab",0);'}}
]};
const f=makeFixture(synthetic);
let o=f.run('read');assert.equal(o.ok,true);assert.equal(o.records.length,2);assert.equal(o.records.find(r=>r.kind==='ComaIndex').value,'E4M6V5');assert.equal(o.meds.length,3);assert.equal(o.meds[0].kind,'prescription');assert.equal(o.meds[0].from,'12/20');assert.equal(o.meds[0].to,'12/21');assert.equal(o.meds[2].day,'12/21');assert.match(o.meds[2].detail,/暫停/);assert.equal(o.io.length,0);assert.ok(o.warnings.some(x=>x.includes('I/O')));
f.ids[header+'lblChartNo'].textContent='9999999';assert.equal(f.run('read').code,'vitals_patient_mismatch');f.ids[header+'lblChartNo'].textContent=mrn;
f.ids[header+'PatientInDateLabel'].textContent='2026/12/13';assert.equal(f.run('read').code,'vitals_stay_mismatch');f.ids[header+'PatientInDateLabel'].textContent='2026/12/14';
f.btn.value='顯示處方';assert.equal(f.run('action','prescriptions').ok,true);assert.equal(f.btn.clicks,1);assert.equal(f.btn.value,'隱藏處方');
assert.equal(f.run('action','prescriptions').ok,true);assert.equal(f.btn.clicks,1);
const cat=f.ids[base+'ckbHematological'];cat.checked=false;assert.equal(f.run('action','Hematological').ok,true);assert.equal(cat.checked,true);assert.equal(cat.clicks,1);assert.equal(f.run('action','Hematological').ok,true);assert.equal(cat.clicks,1);
f.io.checked=false;assert.equal(f.run('action','IO').ok,true);assert.equal(f.io.checked,true);assert.equal(f.run('action','Lab').code,'vitals_form');
console.log('Vitals parser, source/identity and read-only action tests passed.');
// Optional local attachment-derived fixture, never included in distributable.
if(process.env.VITALS_FIXTURE){
 const data=JSON.parse(fs.readFileSync(process.env.VITALS_FIXTURE,'utf8')),x=makeFixture(data).run('read');
 assert.equal(x.ok,true);assert.equal(x.records.length,data.records.length);assert.equal(x.meds.filter(r=>r.kind==='prescription').length,29);assert.equal(x.meds.filter(r=>r.kind==='MAR').length,160);assert.equal(x.calendar.length,7);assert.ok(x.warnings.some(w=>w.includes('I/O')));
 console.log('Supplied HTML structural fixture: '+x.records.length+' vitals/assessment records, 29 prescription markers, 160 MAR markers, 7 date labels. I/O warning confirmed.');
}
async function workflowTest(kind){
 const c=makeFixture(synthetic).c;let opened=false,clock=0,actions=[],checks=0;
 const existing=['reuse','stale'].includes(kind);
 const tabs=()=>[{id:1,url:'https://workspace.invalid/'},{id:2,url:origin+'/ward'},...(opened||existing?[{id:3,url:origin+'/vitals',status:'complete',openerTabId:1,index:2}]:[])];
 const state={ok:true,shown:false,io:false,states:{Antibiotics:true,Anodyne:true,Hematological:false,Others:false,MAR:false}};
 let currentDoc=existing?'old':'new';
 c.chrome={tabs:{query:async()=>tabs(),get:async id=>tabs().find(t=>t.id===id)}};
 c.bad=code=>({ok:false,code});c.findWardTab=async()=>({ok:true,tabId:2});c.makeForegroundGuard=async()=>({track(){},restoreIfStolen:async()=>{},dispose(){}});
 c.lookup=async()=>({ok:true,patient:{mrn},dates:[admit],documentId:'ward'});
 c.wait=async()=>{clock+=1000;};c.Date=class extends Date{static now(){return clock;}};
 c.run=async(id,fn,args,doc)=>{
  if(id===1){checks++;return {documentId:'workspace',result:kind==='switch'&&checks>4?{ok:false}:{ok:true,mrn,caseId:'11111111-1111-4111-8111-111111111111'}};}
  if(id===2){opened=true;return {documentId:'ward',result:{ok:true,admissionDate:admit}};}
  const mode=args[4],choice=args[5];
  if(mode==='arm-open')return {documentId:'old',result:{ok:true}};
  if(mode==='probe')return {documentId:currentDoc,result:{...state,changed:kind==='reuse'}};
  if(mode==='action'){actions.push(choice);if(choice==='prescriptions')state.shown=true;else if(choice==='IO')state.io=true;else {state.states[choice]=true;state.io=false;}
   const oldDoc=currentDoc;if(choice!=='IO')currentDoc='doc-'+actions.length;
   return {documentId:oldDoc,result:{ok:true}};}
  if(mode==='read')return {documentId:currentDoc,result:{ok:true,records:[{}],meds:[{}],io:['synthetic'],warnings:[]}};
  return {documentId:doc,result:{ok:true}};
 };
 const result=await c.vitalsWorkflow({tab:{id:1},documentId:'workspace'},request,{workspace:{origin:'https://workspace.invalid'},his:{origin}});
 if(kind==='stale'){assert.equal(result.code,'vitals_stale');assert.equal(actions.length,0);}
 else if(kind==='switch'){assert.equal(result.code,'vitals_case');}
 else{assert.equal(result.ok,true,kind+': '+JSON.stringify(result)+' actions='+JSON.stringify(actions));assert.deepEqual(actions,['prescriptions','IO','Hematological','Others','MAR','IO']);}
}
(async()=>{for(const kind of ['new','reuse','stale','switch'])await workflowTest(kind);console.log('Vitals workflow: new/reused windows, sequential postbacks, I/O reset, stale and case-change protection passed.');})().catch(e=>{console.error(e);process.exitCode=1;});
