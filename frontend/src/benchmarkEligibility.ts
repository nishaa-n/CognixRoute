type Data=Record<string,any>;
const removed=new Set(['image','vision','image_understanding','chart_interpretation','object_detection','image_ocr','ocr']);
export function removedImageCase(row:Data){
 return ['category','intent','intent_category'].some(k=>removed.has(String(row[k]||'').toLowerCase())) ||
 (row.attachments||[]).some((name:any)=>/\.(png|jpe?g|webp|gif|bmp|tiff?|heic|avif)(?:\?|$)/i.test(String(name))) ||
 (row.reference_routing?.operations_any||[]).some((name:string)=>['vision','vision_extract','object_detect','image_ocr'].includes(name));
}
