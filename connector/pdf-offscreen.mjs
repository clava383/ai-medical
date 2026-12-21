import {loadEngine,parsePDF} from './pdf-parser.mjs';
const engine=loadEngine();
let busy=false;
chrome.runtime.onMessage.addListener((msg,sender,reply)=>{
 if(sender.id!==chrome.runtime.id||sender.tab||msg.target!=='clinical-pdf-offscreen')return;
 if(msg.type==='pdf:ready'){engine.then(lib=>reply({ok:!!lib}),()=>reply({ok:false}));return true;}
 if(msg.type!=='pdf:parse'||busy||typeof msg.base64!=='string'||msg.base64.length>11200000||!/^\d{1,32}$/.test(msg.mrn||'')){reply({ok:false,code:'pdf_parse'});return;}
 busy=true;
 (async()=>parsePDF(await engine,msg.base64,msg.mrn,msg.label))().then(reply,()=>reply({ok:false,code:'pdf_parse'})).finally(()=>{busy=false;});
 return true;
});
// Only while the parsing document is open for an active capture. No PHI in heartbeats.
setInterval(()=>{chrome.runtime.sendMessage({type:'pdf:heartbeat'}).catch(()=>{});},15000);
