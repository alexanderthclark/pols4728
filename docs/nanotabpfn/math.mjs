export const clamp=(x,a=0,b=1)=>Math.max(a,Math.min(b,x));
export const mix=(a,b,t)=>a+(b-a)*t;
export const smooth=t=>{t=clamp(t);return t*t*(3-2*t)};
export const escape=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
export const difference=(a,b)=>a.map((v,i)=>b[i]-v);
export const weighted=(w,values)=>values[0].map((_,k)=>w.reduce((s,a,i)=>s+a*values[i][k],0));
export const softmax=v=>{const m=Math.max(...v),z=v.map(x=>Math.exp(x-m)),s=z.reduce((a,b)=>a+b,0);return z.map(x=>x/s)};
export const stage=(condition,id)=>condition.stages.find(s=>s.id===id);
export const last=condition=>condition.stages.at(-1);
export const queryName=x=>(x[0]?'Brown':'Black')+' · '+(x[1]?'lie down':'fight');
export function maxAbs(a){let m=0;const walk=v=>{if(Array.isArray(v))v.forEach(walk);else if(typeof v==='number')m=Math.max(m,Math.abs(v))};walk(a);return m||1}
