const tsC={ink:'#242424',muted:'#606060',blue:'#234e70',rust:'#a54f32',rule:'#d8d8d8',pale:'#edf3f7'};
const tsClamp=v=>Math.max(0,Math.min(1,v));
const tsEscape=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const tsText=(x,y,s,size=24,color=tsC.ink,anchor='start',extra='')=>`<text x="${x}" y="${y}" fill="${color}" font-size="${size}" text-anchor="${anchor}" ${extra}>${tsEscape(s)}</text>`;
const tsRect=(x,y,w,h,fill='none',stroke=tsC.rule,extra='')=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${fill}" stroke="${stroke}" ${extra}/>`;
const tsLine=(x1,y1,x2,y2,color=tsC.rule,extra='')=>`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${color}" stroke-width="1.5" ${extra}/>`;
const tsArrow=(x1,y1,x2,y2,color=tsC.blue)=>tsLine(x1,y1,x2,y2,color,'marker-end="url(#ts-arrow)"');
const tsMath=(x,y,w,h,formula,size=28,color=tsC.ink)=>`<foreignObject x="${x}" y="${y}" width="${w}" height="${h}"><div xmlns="http://www.w3.org/1999/xhtml" class="ts-math" style="font-size:${size}px;color:${color};text-align:center;line-height:1.2">${katex.renderToString(formula,{throwOnError:true,trust:false,strict:'error',displayMode:true})}</div></foreignObject>`;
const tsDefs=`<defs><marker id="ts-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M1 1L7 4L1 7" fill="none" stroke="context-stroke" stroke-width="1.3"/></marker></defs>`;

function tsArchitecture(t){
 let s=tsText(155,82,'Time-feature table',25,tsC.ink,'middle');
 s+=tsText(68,130,'Time',23,tsC.muted,'middle')+tsText(160,130,'Features',23,tsC.muted,'middle')+tsText(264,130,'Target',23,tsC.muted,'middle');
 [13,10,7,12,13,10,'?','?'].forEach((value,i)=>{
  const y=150+i*36,query=i>=6,color=query?tsC.rust:tsC.blue;
  s+=tsRect(28,y,270,31,query?'#fff6f2':'#fff',query?tsC.rust:tsC.rule);
  s+=tsText(68,y+25,i+1,23)+tsText(160,y+25,`${[1,0,-1,0][i%4]}, ${[0,-1,0,1][i%4]}`,23)+tsText(264,y+25,value,24,color,'middle');
 });
 s+=tsText(158,480,'Future labels hidden',23,tsC.muted,'middle');
 s+=tsRect(355,55,500,470,'#fff',tsC.rule);
 s+=tsText(605,102,'Pretrained TabPFN regressor',26,tsC.ink,'middle');
 s+=tsRect(382,160,180,85,tsC.pale,tsC.blue)+tsText(472,195,'Cell',25,tsC.blue,'middle')+tsText(472,226,'embeddings',25,tsC.blue,'middle');
 s+=tsRect(643,160,180,85,tsC.pale,tsC.blue)+tsText(733,195,'Column & row',23,tsC.blue,'middle')+tsText(733,226,'attention',25,tsC.blue,'middle');
 s+=tsArrow(298,203,375,203)+tsArrow(568,203,636,203);
 const movingX=298+tsClamp(t/.55)*77;
 s+=tsRect(movingX-5,198,10,10,tsC.rust,'none',`opacity="${t<.55?1:0}"`);
 s+=`<g opacity="${tsClamp((t-.25)/.3)}">`+tsArrow(733,252,733,310)+tsText(605,346,'Predictive distribution',25,tsC.ink,'middle');
 const mass=[.05,.1,.2,.3,.2,.1,.05];
 mass.forEach((p,i)=>{const h=p*330*tsClamp((t-.35)/.55);s+=tsRect(480+i*36,470-h,31,h,tsC.blue,'none')});
 s+=tsLine(470,472,740,472)+tsText(605,506,'Continuous target',23,tsC.muted,'middle')+'</g>';
 s+=tsText(450,585,'Temporal features adapt the input table.',26,tsC.muted,'middle');
 return s;
}

const tsRows=Array.from({length:8},(_,i)=>{const n=i+1;return[n,[1,0,-1,0][i%4],[0,-1,0,1][i%4],[4,7].includes(n)?1:0,[13,10,7,12,13,10,'?','?'][i]]});
function tsTime(t){
 const x=70,w=152,y=110,h=49;let s='';
 const heads=[String.raw`t`,String.raw`\sin(2\pi t/4)`,String.raw`\cos(2\pi t/4)`,String.raw`H_t`,String.raw`Y_t`];
 heads.forEach((a,j)=>s+=tsMath(x+j*w,35,w,60,a,j===1||j===2?23:28));
 tsRows.forEach((row,i)=>{
  const yy=y+i*h+(i>=6?15:0),query=i>=6;
  s+=tsRect(x,yy,5*w,h-5,query?'#fff6f2':'#fff',query?tsC.rust:tsC.rule);
  row.forEach((v,j)=>{
   const alpha=j>0&&j<4?tsClamp(t*4-(j-1)*.65):1;
   s+=tsText(x+(j+.5)*w,yy+30,v,26,j===4?(query?tsC.rust:tsC.blue):tsC.ink,'middle',`opacity="${alpha}"`);
  });
 });
 s+=tsLine(x, y+6*h+3,x+5*w,y+6*h+3,tsC.muted,'stroke-dasharray="4 5"');
 s+=tsText(450,560,'Time features are known for the future rows.',25,tsC.muted,'middle');
 s+=tsText(450,602,'H = holiday indicator · illustrative four-step cycle',23,tsC.muted,'middle');
 return s;
}

function tsForecast(t){
 const x=55,w=158;let s='';
 [String.raw`t`,String.raw`\sin(2\pi t/4)`,String.raw`\cos(2\pi t/4)`,String.raw`H_t`,String.raw`Y_t`].forEach((a,j)=>s+=tsMath(x+j*w,15,w,58,a,j===1||j===2?22:27));
 [7,-1,0,1,'?'].forEach((v,j)=>{s+=tsRect(x+j*w,92,w,53,'#fff6f2',tsC.rust)+tsText(x+(j+.5)*w,127,v,27,j===4?tsC.rust:tsC.ink,'middle')});
 s+=tsRect(55,220,270,70,'#fff',tsC.blue)+tsText(190,263,'Historical rows',25,tsC.blue,'middle');
 s+=tsRect(440,220,360,70,tsC.pale,tsC.blue)+tsText(620,263,'TabPFN regressor',26,tsC.blue,'middle');
 s+=tsArrow(332,255,432,255)+tsArrow(620,151,620,212);
 s+=`<g opacity="${tsClamp((t-.15)/.25)}">`+tsArrow(620,296,620,329)+tsText(450,360,'Illustrative distribution',25,tsC.muted,'middle');
 const mass=[.05,.1,.2,.3,.2,.1,.05],base=490;
 mass.forEach((p,i)=>{const h=300*p*tsClamp((t-.3)/.45);s+=tsRect(240+i*60,base-h,53,h,tsC.blue,'none')});
 s+=tsLine(225,base+2,675,base+2)+tsText(266,522,'6',24,tsC.muted,'middle')+tsText(446,522,'9',24,tsC.blue,'middle')+tsText(626,522,'12',24,tsC.muted,'middle');
 s+=tsLine(446,385,446,base,tsC.rust,'stroke-dasharray="4 4"')+'</g>';
 s+=tsMath(20,550,860,68,String.raw`\widehat y_{T+h}=\int y\,p\!\left(y\mid D_T,\phi(T+h)\right)\,dy`,27);
 return s;
}

function tsLags(t){
 let s=tsText(450,29,'Custom one-step TabPFN setup',25,tsC.muted,'middle');
 s+=tsMath(40,43,820,78,String.raw`\mathbb E[Y_t\mid\mathcal F_{t-1}]=10+0.6Y_{t-1}+2X_{t-1}`,25);
 s+=tsText(70,155,'Historical rows (excerpt)',23,tsC.muted);
 const x=70,w=250,y=210,h=48;
 [String.raw`y_{s-1}`,String.raw`x_{s-1}`,String.raw`y_s`].forEach((a,j)=>s+=tsMath(x+j*w,157,w,48,a,27));
 [[10,1,18],[18,2,25],[25,0,20],[20,3,'?']].forEach((row,i)=>{
  const yy=y+i*h+(i===3?18:0),query=i===3;
  s+=tsRect(x,yy,3*w,h-4,query?'#fff6f2':'#fff',query?tsC.rust:tsC.rule);
  row.forEach((v,j)=>s+=tsText(x+(j+.5)*w,yy+30,v,26,query&&j===2?tsC.rust:tsC.ink,'middle'));
 });
 s+=`<g opacity="${tsClamp((t-.35)/.4)}">`+tsText(450,458,'Toy conditional mean',24,tsC.muted,'middle')+tsMath(40,468,820,65,String.raw`10+0.6(20)+2(3)=28`,33,tsC.blue)+'</g>';
 s+=tsText(450,570,'A prediction function can approximate this relation',23,tsC.muted,'middle')+tsText(450,603,'without reporting its coefficients.',23,tsC.muted,'middle');
 return s;
}

function tsHorizon(t){
 let s=tsMath(90,20,720,65,String.raw`T=4:\qquad Y_4=20,\quad X_4=3`,31);
 s+=tsText(450,119,'Assume future X values are supplied.',24,tsC.muted,'middle');
 const x=60,w=260;
 s+=tsText(x+w/2,180,'Forecast',25,tsC.muted,'middle')+tsText(x+1.5*w,180,'Required lag',25,tsC.muted,'middle')+tsText(x+2.5*w,180,'At time 4',25,tsC.muted,'middle');
 s+=tsRect(x,205,3*w,73,'#fff',tsC.rule)+tsMath(x,210,w,63,String.raw`Y_5`,30)+tsMath(x+w,210,w,63,String.raw`Y_4=20`,30)+tsText(x+2.5*w,251,'Known',26,tsC.blue,'middle');
 s+=`<g opacity="${tsClamp(t*2)}">`+tsRect(x,298,3*w,73,'#fff6f2',tsC.rust)+tsMath(x,303,w,63,String.raw`Y_6`,30)+tsMath(x+w,303,w,63,String.raw`Y_5=?`,30,tsC.rust)+tsText(x+2.5*w,344,'Unknown',26,tsC.rust,'middle')+'</g>';
 s+=`<g opacity="${tsClamp((t-.3)/.35)}">`+tsText(65,435,'TabPFN-TS: known future time features.',25,tsC.blue)+tsText(65,486,'Custom lags: recurse, or build horizon-specific inputs.',25,tsC.ink)+'</g>';
 s+=tsText(450,585,'Evaluate by forecasting forward from past data.',24,tsC.muted,'middle');
 return s;
}

export function renderTimeSeries(view,t){
 const progress=tsClamp(t),views={tsArchitecture,tsTime,tsForecast,tsLags,tsHorizon};
 if(!views[view])throw new Error(`Unknown time-series view: ${view}`);
 return tsDefs+views[view](progress);
}
