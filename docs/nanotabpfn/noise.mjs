import {clamp,escape,maxAbs} from './math.mjs';
import {bearComparisonResults} from '../tabular-foundation-models/bear-comparison-results.mjs?v=34';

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

function largerModelBenchmark(){
 let b=nt(450,70,'Mean test ROC AUC',27,NC.muted,'middle');
 b+=nt(460,155,'0 noise columns',24,NC.muted,'middle')+nt(740,155,'10 noise columns',24,NC.muted,'middle');
 b+='<line x1="45" y1="180" x2="870" y2="180" stroke="'+NC.rule+'"/>';
 [{id:'tabicl_v2',label:'TabICLv2',color:NC.blue},{id:'random_forest',label:'Random forest',color:NC.rust}].forEach((model,i)=>{
  const y=275+i*145;
  b+=nt(50,y,model.label,30,model.color);
  ['signal_only','continuous_noise'].forEach((id,j)=>{
   const score=bearComparisonResults.cases.find(c=>c.model===model.id&&c.id===id).mean_auc;
   b+=nt(460+j*280,y+5,score.toFixed(3),52,model.color,'middle',`data-tip="${escape(model.label)} · ${id==='signal_only'?'0':'10'} noise columns · mean ROC AUC ${score.toFixed(6)}"`);
  });
 });
 b+=nt(450,550,`Population oracle: ${bearComparisonResults.metadata.population_oracle_auc.toFixed(3)}`,22,NC.muted,'middle');
 return b;
}

export function renderNoise(noise,view,t){
 if(view==='noiseInputs')return noiseInputs(noise,t);
 if(view==='noiseOutputs')return noiseOutputs(noise,t);
 if(view==='noiseBenchmark')return largerModelBenchmark();
 return noisePerformance(noise,t);
}
