/* Local PDF text only. Do not supply passwords, bypass copy restrictions, OCR or send PDF to a third party. */
export async function loadEngine(){try{const lib=await import('./vendor/pdfjs/build/pdf.mjs');lib.GlobalWorkerOptions.workerSrc=chrome.runtime.getURL('vendor/pdfjs/build/pdf.worker.mjs');return lib;}catch{return null;}}
export function validatePDFText(text,mrn,label){
 const fail=code=>({ok:false,code});text=String(text||'').trim();if(!text)return fail('pdf_text_empty');if(text.length>100000)return fail('pdf_text_limit');
 const ids=[...text.matchAll(/(?:\bMRN|病歷號(?:碼)?|\bID)\s*[:：]?\s*(\d{5,32})\b/gi)].map(m=>m[1]);
 // The source is already bound to the verified patient timeline. Missing text MRN is not an error.
 if(ids.some(x=>x!==mrn))return fail('timeline_patient_mismatch');
 const day=s=>{const m=s.match(/(\d{4})[/-](\d{1,2})[/-](\d{1,2})/);if(!m)return null;const d=new Date(Date.UTC(+m[1],+m[2]-1,+m[3]));return d.getUTCFullYear()===+m[1]&&d.getUTCMonth()===+m[2]-1&&d.getUTCDate()===+m[3]?d.toISOString().slice(0,10):null;};
 const labeled=[...text.matchAll(/(?:檢查(?:日期|時間|日)|Exam(?:ination)?\s*(?:Date|Time)|Study\s*Date)\s*[:：]?\s*(\d{4}[/-]\d{1,2}[/-]\d{1,2})/gi)].map(m=>day(m[1])).filter(Boolean);
 // ECG template observed to contain a timestamp, not a labeled exam date. Use only a unique date-time.
 const stamps=[...text.matchAll(/\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\s+\d{1,2}:\d{2}(?::\d{2})?\b/g)].map(m=>day(m[0])).filter(Boolean);
 const dates=[...new Set(labeled.length?labeled:label==='電'?stamps:[])];
 // No guessed dates: preserve undated text, visibly marked as outside verified date filtering.
 return {ok:true,date:dates.length===1?dates[0]:'',title:({'電':'電｜ECG 等檢查（PDF）','鏡':'鏡｜內視鏡檢查（PDF）','超':'超｜超音波檢查（PDF）','外':'外｜手術紀錄（PDF）','導':'導｜導管處置（PDF）','化':'化｜化學治療（PDF）','放':'放｜放射治療（PDF）'})[label]||'其他檢查（PDF）',text};
}
export async function parsePDF(lib,base64,mrn,label){
 const fail=code=>({ok:false,code});if(!lib)return fail('pdf_engine_missing');let task,doc;
 try{const bytes=Uint8Array.from(atob(base64),x=>x.charCodeAt(0));if(bytes.length>8*1024*1024)return fail('pdf_byte_limit');
  const root=chrome.runtime.getURL('vendor/pdfjs/');task=lib.getDocument({data:bytes,isEvalSupported:false,enableXfa:false,disableFontFace:true,useSystemFonts:false,useWasm:false,cMapUrl:root+'cmaps/',cMapPacked:true,standardFontDataUrl:root+'standard_fonts/'});
  task.onPassword=()=>{void task.destroy();};doc=await task.promise;
  const flags=await doc.getPermissions();const copy=lib.PermissionFlag?.COPY;if(flags!==null&&(!Number.isInteger(copy)||!(flags instanceof Set?flags.has(copy):Array.isArray(flags)&&flags.includes(copy))))return fail('pdf_permission');
  const totalPages=doc.numPages;if(!Number.isSafeInteger(totalPages)||totalPages<1)return fail('pdf_parse');const pagesRead=totalPages>30?5:totalPages;let text='';
  for(let n=1;n<=pagesRead;n++){const p=await doc.getPage(n),content=await p.getTextContent();let line='';for(const x of content.items){if(typeof x.str!=='string')continue;line+=x.str+(x.hasEOL?'\n':' ');}text+=line.trim()+'\n\n';if(text.length>100000)return fail('pdf_text_limit');}
  const result=validatePDFText(text,mrn,label);return result.ok?{...result,totalPages,pagesRead}:result;
 }catch{return fail('pdf_parse');}finally{try{await task?.destroy();}catch{}}
}
