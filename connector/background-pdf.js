const OFFSCREEN_PDF_PATH='pdf-offscreen.html';
let offscreenCreating=null;
async function hasPDFOffscreen(){
 if(!chrome.offscreen?.createDocument)return false;
 if(chrome.runtime.getContexts){const c=await chrome.runtime.getContexts({contextTypes:['OFFSCREEN_DOCUMENT'],documentUrls:[chrome.runtime.getURL(OFFSCREEN_PDF_PATH)]});return c.length>0;}
 if(typeof clients!=='undefined'){const c=await clients.matchAll();return c.some(x=>x.url===chrome.runtime.getURL(OFFSCREEN_PDF_PATH));}
 return false;
}
async function ensurePDFOffscreen(){
 if(!chrome.offscreen?.createDocument)return false;
 try{
  if(!await hasPDFOffscreen()){
   if(!offscreenCreating)offscreenCreating=chrome.offscreen.createDocument({url:OFFSCREEN_PDF_PATH,reasons:['WORKERS'],justification:'Parse hospital-authorized PDF text locally using PDF.js worker without opening a visible tab.'});
   try{await offscreenCreating;}finally{offscreenCreating=null;}
  }
  for(let i=0;i<3;i++){try{const r=await chrome.runtime.sendMessage({target:'clinical-pdf-offscreen',type:'pdf:ready'});if(r&&typeof r.ok==='boolean')return r.ok;}catch{}await wait(200);}
  return false;
 }catch{return false;}
}
async function closePDFOffscreen(){try{if(await hasPDFOffscreen())await chrome.offscreen.closeDocument();}catch{}}
function validatedPDFResult(r){
 const codes=['pdf_engine_missing','pdf_permission','pdf_size','pdf_byte_limit','pdf_page_limit','pdf_text_empty','pdf_text_limit','pdf_text','pdf_parse','pdf_identity','pdf_date_unknown','timeline_patient_mismatch','pdf_parse_timeout'];
 if(r?.ok===true&&typeof r.date==='string'&&(r.date===''||(/^\d{4}-\d{2}-\d{2}$/.test(r.date)&&Number.isFinite(Date.parse(r.date))&&new Date(r.date).toISOString().slice(0,10)===r.date))&&typeof r.title==='string'&&r.title.length<=200&&typeof r.text==='string'&&r.text.length<=100000&&r.text.trim())return {ok:true,date:r.date,title:r.title,text:r.text,...(Number.isSafeInteger(r.totalPages)&&r.totalPages>0&&r.pagesRead===(r.totalPages>30?5:r.totalPages)?{totalPages:r.totalPages,pagesRead:r.pagesRead}:{})};
 return {ok:false,code:codes.includes(r?.code)?r.code:'pdf_parse'};
}
async function parseBackgroundPDF(job,source){
 if(job.cancelled)return bad('timeline_cancelled');
 let timer;
 try{
  const result=await Promise.race([chrome.runtime.sendMessage({target:'clinical-pdf-offscreen',type:'pdf:parse',base64:source.base64,label:source.label,mrn:job.importContext.mrn}),new Promise(r=>{timer=setTimeout(()=>r(bad('pdf_parse_timeout')),35000);})]);
  if(job.cancelled)return bad('timeline_cancelled');
  if(result?.code==='pdf_parse_timeout'){await closePDFOffscreen();job.pdfReady=await ensurePDFOffscreen();}
  return validatedPDFResult(result);
 }catch{return bad('pdf_parse');}finally{clearTimeout(timer);}
}
