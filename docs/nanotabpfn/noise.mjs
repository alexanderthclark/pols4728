import {clamp,escape,maxAbs} from './math.mjs';
import {contextSweepResults} from './data/context-sweep-results.mjs?v=38';

const NC={ink:'#242424',muted:'#606060',blue:'#234e70',rust:'#a54f32',rule:'#d5d5d5'};
const nt=(x,y,s,size=22,fill=NC.ink,anchor='start',extra='')=>`<text x="${x}" y="${y}" fill="${fill}" font-size="${size}" text-anchor="${anchor}" ${extra}>${escape(s)}</text>`;
const nr=(x,y,w,h,fill='none',stroke='none',extra='')=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${fill}" stroke="${stroke}" ${extra}/>`;
function ncolor(v,scale){const target=v<0?[165,79,50]:[35,78,112],t=clamp(Math.abs(v)/scale);return `rgb(${target.map(k=>Math.round(255+(k-255)*t)).join(',')})`}
function nvector(v,x,y,w,h,scale,label){return v.map((a,i)=>nr(x+i*w/v.length,y,w/v.length+.05,h,ncolor(a,scale),'none',`data-tip="${escape(label)} · coordinate ${i+1}: ${a.toFixed(5)}"`)).join('')}
const nappear=(t,i)=>i===0?1:clamp(t*3-i+1);

function noiseInputs(n,t){
 const c=n.conditions[Math.min(n.conditions.length-1,Math.floor(t*n.conditions.length))],count=c.n_noise;
 let b=nt(80,37,'Brown',21,NC.muted,'middle')+nt(190,37,'Lie down',21,NC.muted,'middle')+nt(495,37,`${count} noise columns`,23,NC.muted,'middle')+nt(815,37,'Survived',21,NC.muted,'middle');
 const rows=[...n.context.x,...n.queries.x];
 rows.forEach((row,i)=>{
  const y=70+i*22+(i>=16?20:0),values=[row[0],row[1],i<16?n.context.y[i]:'?'];
  [35,145,770].forEach((x,j)=>b+=nr(x,y,90,17,'white',i<16?NC.rule:NC.ink)+nt(x+45,y+16,values[j],19,NC.ink,'middle'));
  for(let j=0;j<count;j++){
   const value=c.noise_x[i][j],w=460/count,x=265+j*w;
   b+=nr(x,y,Math.max(1,w-1),17,ncolor(value,4),'none',`data-tip="${i<16?'Context '+(i+1):'Query '+(i-15)} · noise ${j+1}: ${value.toFixed(3)}"`);
   if(count<=3)b+=nt(x+w/2,y+14,value.toFixed(2),16,NC.ink,'middle');
  }
 });
 b+='<line x1="30" y1="425" x2="865" y2="425" stroke="#d5d5d5" stroke-dasharray="4 5"/>';
 b+=nt(450,600,'The original columns and outcomes stay fixed.',22,NC.muted,'middle');
 return b;
}

function noiseOutputs(n,t){
 const scale=Math.max(...n.conditions.map(c=>maxAbs(c.final_embeddings)));
 let b=nt(35,65,'Noise columns',21,NC.muted)+nt(220,65,'Final target embedding',22,NC.muted)+nt(685,65,'Survival',22,NC.muted);
 n.conditions.forEach((c,i)=>{
  const y=125+i*112,p=c.probabilities[3][1];
  b+=`<g opacity="${nappear(t,i)}">`+nt(85,y+25,c.n_noise,28,NC.ink,'middle');
  b+=nvector(c.final_embeddings[19][2],220,y,390,32,scale,`${c.n_noise} noise columns, final query-target embedding`)+nr(220,y,390,32,'none',NC.rule);
  b+=nt(685,y+28,`${(p*100).toFixed(1)}%`,32,NC.blue)+'</g>';
 });
 b+=nt(450,595,'All four runs start with the same target embedding.',22,NC.muted,'middle');
 return b;
}

function noisePerformance(n,t){
 const x=220,w=550;
 let b=nt(35,65,'Noise columns',21,NC.muted)+nt(x,65,'ROC AUC',25,NC.muted);
 for(const tick of [0,.5,1])b+=nt(x+w*tick,105,tick.toFixed(1),18,NC.muted,'middle');
 b+=`<line x1="${x+w*.5}" y1="118" x2="${x+w*.5}" y2="520" stroke="${NC.rule}" stroke-dasharray="4 5"/>`;
 n.conditions.forEach((c,i)=>{
  const score=n.evaluation.summary.find(s=>s.n_noise===c.n_noise).mean_auc,y=135+i*100;
  b+=`<g opacity="${nappear(t,i)}">`+nt(85,y+25,c.n_noise,28,NC.ink,'middle')+nr(x,y,w,32,'#f0f0f0')+nr(x,y,w*score,32,NC.blue)+nt(x+w+20,y+25,score.toFixed(3),26,NC.blue)+'</g>';
 });
 b+=nt(450,595,'Same contexts. Same test outcomes. Added noise.',22,NC.muted,'middle');
 return b;
}

export function contextSweepSummary(results,nContext=16){
 return results.summary.filter(row=>(row.n_context??results.metadata.n_context)===nContext);
}

export function blendContextSummaries(from,to,progress){
 const t=clamp(progress),previous=new Map(from.map(row=>[`${row.model}:${row.n_noise}`,row.mean_auc]));
 return to.map(row=>({...row,mean_auc:(previous.get(`${row.model}:${row.n_noise}`)??row.mean_auc)*(1-t)+row.mean_auc*t}));
}

export function noiseSweepPlot(results,{contextSize=16,contextFrom=null,contextProgress=1}={}){
 const {metadata}=results;
 const measured=contextSweepSummary(results,contextSize);
 const animating=contextFrom!==null&&contextProgress<1;
 const summary=animating?blendContextSummaries(contextFrom,measured,contextProgress):measured;
 const models=[
  {id:'nanotabpfn',label:'nanoTabPFN',color:'#6990af',width:2.5},
  {id:'tabicl_v2',label:'TabICLv2',color:NC.blue,width:4.5},
  {id:'random_forest',label:'Random forest',color:NC.rust,width:4.5},
 ];
 const left=105,right=850,top=110,bottom=490,floor=.5;
 const ceiling=Math.max(.75,Math.ceil(Math.max(...results.summary.map(r=>r.mean_auc))*20)/20);
 const x=count=>left+(right-left)*count/64,y=auc=>bottom-(auc-floor)/(ceiling-floor)*(bottom-top);
 const below=summary.some(r=>r.mean_auc<floor);
 let b=`<defs><clipPath id="noise-sweep-clip"><rect x="${left}" y="${top}" width="${right-left}" height="${bottom-top}"/></clipPath></defs>`;
 models.forEach((model,i)=>{
  const at=115+i*252;
  b+=`<line x1="${at}" y1="38" x2="${at+42}" y2="38" stroke="${model.color}" stroke-width="${model.width}"/>`;
  b+=nt(at+54,45,model.label,22,model.color);
 });
 b+=nt(left,85,'Mean ROC AUC',21,NC.muted);
 for(let tick=floor;tick<ceiling+.001;tick+=.05){
  const at=y(tick);
  b+=`<line x1="${left}" y1="${at}" x2="${right}" y2="${at}" stroke="${NC.rule}" stroke-opacity=".65"/>`;
  b+=nt(left-18,at+6,tick.toFixed(2),19,NC.muted,'end');
 }
 for(const tick of [0,8,16,24,32,40,48,56,64]){
  const at=x(tick);
  b+=`<line x1="${at}" y1="${bottom}" x2="${at}" y2="${bottom+6}" stroke="${NC.muted}"/>`;
  b+=nt(at,bottom+42,tick,19,NC.muted,'middle');
 }
 b+=`<line x1="${left}" y1="${bottom}" x2="${right}" y2="${bottom}" stroke="${NC.muted}"/>`;
 const oracle=metadata.population_oracle_auc;
 b+=`<line data-series="oracle" x1="${left}" y1="${y(oracle)}" x2="${right}" y2="${y(oracle)}" stroke="${NC.muted}" stroke-width="1.7" stroke-dasharray="7 6"/>`;
 b+=nt(right,y(oracle)-10,`Oracle ${oracle.toFixed(3)}`,19,NC.muted,'end');
 models.forEach((model,modelIndex)=>{
  const rows=summary.filter(r=>r.model===model.id).sort((a,b)=>a.n_noise-b.n_noise);
  const path=rows.map((r,i)=>`${i?'L':'M'}${x(r.n_noise)},${y(r.mean_auc)}`).join(' ');
  b+=`<path data-series="${model.id}" d="${path}" fill="none" stroke="${model.color}" stroke-width="${model.width}" stroke-linejoin="round" stroke-linecap="round" clip-path="url(#noise-sweep-clip)"/>`;
  rows.forEach(r=>{
   const cx=x(r.n_noise),cy=y(r.mean_auc),triangleY=bottom+2+modelIndex*7;
   const tip=animating?'':` data-tip="${escape(`${model.label} · ${contextSize.toLocaleString()} context rows · ${r.n_noise} noise columns · mean ROC AUC ${r.mean_auc.toFixed(4)} · Monte Carlo SE ${r.se_auc.toFixed(4)} across ${r.n_seeds} contexts`)}"`;
   if(r.mean_auc<floor){
    b+=`<path data-below-axis="${model.id}" d="M${cx-3},${triangleY} L${cx+3},${triangleY} L${cx},${triangleY+5} Z" fill="${model.color}" ${tip}/>`;
   }else{
    b+=`<circle cx="${cx}" cy="${cy}" r="5" fill="transparent" ${tip}/>`;
   }
  });
 });
 b+=nt((left+right)/2,568,'Noise columns',23,NC.muted,'middle');
 if(below)b+=nt((left+right)/2,594,'Triangles mark means below 0.50; hover for the values.',17,NC.muted,'middle');
 return b;
}

export function renderNoise(noise,view,t,scene={}){
 if(view==='noiseInputs')return noiseInputs(noise,t);
 if(view==='noiseOutputs')return noiseOutputs(noise,t);
 if(view==='noiseBenchmark')return noiseSweepPlot(contextSweepResults,scene);
 return noisePerformance(noise,t);
}
