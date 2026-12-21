import {loadEngine,parsePDF} from './pdf-parser.mjs';
const lib=await loadEngine();globalThis.pdfAutoAvailable=!!lib;document.getElementById('pdf-engine-status').textContent=lib?'PDF.js：本機解析器已載入（實際報告存取待確認）':'PDF.js：尚未安裝或載入失敗；請依 README 執行一次性安裝。';
let busy=false;
globalThis.processPDFTask=async function(id){if(!lib||busy)return;busy=true;try{const t=await chrome.runtime.sendMessage({type:'preview:pdf-take',id});if(!t?.ok)return;const result=await parsePDF(lib,t.base64,t.mrn,t.label);await chrome.runtime.sendMessage({type:'preview:pdf-result',id,result});}catch{}finally{busy=false;}};
